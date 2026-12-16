from __future__ import annotations

import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from preprocessing.csv_io import code_column_dtypes, read_csv_prefix
from profiling.sampling import DeterministicReservoirSampler
from typing import Any

import pandas as pd

import config
from llm_guided.pipeline import LLMGuidedPipeline
from llm_guided.providers import ProviderRouter
from preprocessing.csv_runtime import run_csv_chunks

PREFIX_ROWS = config.PROFILE_MAX_ROWS
DEFAULT_MAX_FILES = 5


def read_prefix(path: str | Path, rows: int = PREFIX_ROWS) -> pd.DataFrame:
    source = Path(path)
    if rows <= 0:
        raise ValueError("rows must be positive")
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        return read_csv_prefix(source, rows)
    if source.suffix.lower() == ".json":
        return pd.read_json(source, lines=True, nrows=rows)
    raise ValueError(f"Unsupported source format: {source.name}")



def read_profile_sample(
    path: str | Path,
    rows: int = PREFIX_ROWS,
    *,
    seed: int = config.DETECTION_SAMPLE_SEED,
    chunksize: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan the complete source and return a deterministic uniform sample.

    This is separate from read_prefix(), which remains the bounded,
    source-order scope used for execution-aligned evaluation.
    """
    source = Path(path)
    if rows <= 0:
        raise ValueError("rows must be positive")
    chunk_rows = int(chunksize or config.CSV_CHUNK_SIZE)
    if chunk_rows <= 0:
        raise ValueError("chunksize must be positive")
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        chunks = pd.read_csv(
            source,
            chunksize=chunk_rows,
            low_memory=False,
            dtype=code_column_dtypes(source),
        )
    elif source.suffix.lower() == ".json":
        chunks = pd.read_json(source, lines=True, chunksize=chunk_rows)
    else:
        raise ValueError(f"Unsupported source format: {source.name}")

    sampler = DeterministicReservoirSampler(rows, seed=seed)
    for chunk in chunks:
        sampler.update(chunk)
    metadata = sampler.metadata()
    metadata["source_file"] = str(source.resolve())
    return sampler.dataframe(), metadata


def read_schema_columns(path: str | Path) -> list[str]:
    source = Path(path)
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        columns = pd.read_csv(source, nrows=0).columns
    elif source.suffix.lower() == ".json":
        columns = pd.read_json(source, lines=True, nrows=1).columns
    else:
        raise ValueError(f"Unsupported source format: {source.name}")
    return [str(column) for column in columns]


def build_global_schema_map(files: dict[str, str | Path]) -> dict[str, Any]:
    return {"files": [
        {"file_name": Path(path).name, "columns": read_schema_columns(path)}
        for name, path in sorted(files.items())
    ]}


def _profile_prefix(
    table: str,
    frame: pd.DataFrame,
    stage: str,
    sampling_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    columns = {}
    count = len(frame)
    for name in frame.columns:
        series = frame[name]
        item = {
            "physical_dtype": str(series.dtype),
            "row_count": count,
            "null_count": int(series.isna().sum()),
            "null_percentage": round(float(series.isna().mean() * 100), 4) if count else 0.0,
            "distinct_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                q = numeric.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
                item["numeric_summary"] = {
                    "min": float(numeric.min()), "p01": float(q.loc[0.01]),
                    "p25": float(q.loc[0.25]), "median": float(q.loc[0.5]),
                    "p75": float(q.loc[0.75]), "p99": float(q.loc[0.99]),
                    "max": float(numeric.max()),
                }
        columns[str(name)] = item
    return {
        "report_version": "sequential-profile-1.0",
        "stage": stage,
        "dataset": {
            "table_name": table,
            "source_rows_inspected": count,
            "sampling": (
                sampling_metadata.get("method")
                if sampling_metadata else "deterministic_source_prefix"
            ),
            "sampling_details": sampling_metadata or {
                "method": "deterministic_source_prefix",
                "sample_size": count,
                "source_rows_scanned": count,
                "source_scope": "bounded_prefix",
                "representative_sample": False,
            },
        },
        "columns": columns,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def _compact_initial_profile(report: dict[str, Any]) -> dict[str, Any]:
    """Build a small aggregate-only summary for hosted table selection.

    Detailed per-column profiles remain local for audit and preprocessing.
    No sampled values, exact cardinalities, or per-column null counts are sent.
    """
    dataset = report.get("dataset", {}) if isinstance(report, dict) else {}
    summary = report.get("summary", {}) if isinstance(report, dict) else {}
    columns = report.get("columns", {}) if isinstance(report, dict) else {}
    semantic_counts: dict[str, int] = {}
    high_missingness = []
    identifier_columns = []
    for name, details in columns.items():
        if not isinstance(details, dict):
            continue
        semantic = str(details.get("semantic_type") or "unknown")
        semantic_counts[semantic] = semantic_counts.get(semantic, 0) + 1
        try:
            missing_pct = float(details.get("null_percentage", 0) or 0)
        except (TypeError, ValueError):
            missing_pct = 0.0
        if missing_pct >= 95:
            high_missingness.append(str(name))
        if semantic.lower() in {"identifier", "id", "date", "datetime", "timestamp"}:
            identifier_columns.append(str(name))
    return {
        "table_name": dataset.get("table_name"),
        "rows_profiled": dataset.get("rows"),
        "column_count": summary.get("column_count", dataset.get("columns")),
        "missing_cells": dataset.get("missing_cells"),
        "missing_percentage": dataset.get("missing_percentage"),
        "complete_row_percentage": dataset.get("complete_row_percentage"),
        "duplicate_rows": dataset.get("duplicate_rows"),
        "duplicate_percentage": dataset.get("duplicate_percentage"),
        "missing_column_count": summary.get("missing_columns"),
        "all_null_column_count": summary.get("all_null_columns"),
        "high_cardinality_column_count": summary.get("high_cardinality_columns"),
        "semantic_type_counts": semantic_counts,
        "columns_with_at_least_95pct_missing": high_missingness[:10],
        "identifier_or_time_columns": identifier_columns[:10],
    }


def _compact_completed_profile(item: dict[str, Any]) -> dict[str, Any]:
    """Keep only aggregate post-run metadata in subsequent selection prompts."""
    profile = item.get("post_profile") or {}
    dataset = profile.get("dataset", {}) if isinstance(profile, dict) else {}
    columns = profile.get("columns", {}) if isinstance(profile, dict) else {}
    missing_cells = sum(
        int(details.get("null_count", 0) or 0)
        for details in columns.values() if isinstance(details, dict)
    )
    total_cells = int(dataset.get("source_rows_inspected", 0) or 0) * len(columns)
    compact = {
        "table": item.get("table"),
        "status": item.get("status"),
        "selection_rationale": item.get("selection_rationale", ""),
    }
    if profile:
        compact.update({
            "rows_profiled": dataset.get("source_rows_inspected"),
            "column_count": len(columns),
            "missing_cells": missing_cells,
            "missing_percentage": round(100 * missing_cells / total_cells, 3) if total_cells else None,
        })
    if item.get("error"):
        compact["error"] = str(item["error"])[:300]
    return compact


def _select_next_file(
    llm,
    schema_map: dict,
    remaining: list[str],
    completed: list[dict],
    initial_profiles: dict[str, dict] | None = None,
) -> dict:
    prompt = (
        "You sequence EHR table preprocessing. Select exactly one table from REMAINING_TABLES. "
        "Use GLOBAL_SCHEMA_MAP and INITIAL_PROFILE_SUMMARIES to choose a sensible order. Consider completed table post-profiles. "
        "Do not select a name outside REMAINING_TABLES. Return JSON only with keys task, selected_file, rationale. "
        'task must be "file_selection"; selected_file must be one remaining name or "STOP".\n'
        "GLOBAL_SCHEMA_MAP=" + json.dumps(schema_map, ensure_ascii=False, separators=(",", ":")) +
        "\nINITIAL_PROFILE_SUMMARIES=" + json.dumps(initial_profiles or {}, ensure_ascii=False, separators=(",", ":")) +
        "\nREMAINING_TABLES=" + json.dumps(remaining, ensure_ascii=False) +
        "\nCOMPLETED_TABLE_SUMMARIES=" + json.dumps(completed, ensure_ascii=False, separators=(",", ":"))
    )
    # A bounded correction retry handles occasional stale selections without
    # allowing the model to reprocess a table or terminating the whole run.
    feedback = ""
    for attempt in range(2):
        raw = llm.provider.generate_json_validated(
            prompt + feedback, expected_task="file_selection", max_output_tokens=512
        )
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("LLM table-selection response must be a JSON object.")
        selected = result.get("selected_file")
        if selected == "STOP" or selected in remaining:
            result["provider"] = getattr(llm.provider, "last_provider", None)
            result["model"] = getattr(llm.provider, "last_model", None)
            result["selection_attempts"] = attempt + 1
            return result
        feedback = (
            "\nVALIDATION_FEEDBACK=Your previous selection "
            + json.dumps(selected, ensure_ascii=False)
            + " is not in REMAINING_TABLES. Select exactly one name from REMAINING_TABLES "
            + "or STOP. Do not repeat completed or failed tables.\n"
        )
    raise ValueError(
        f"LLM returned an unknown/already completed table after 2 attempts: {selected!r}"
    )


def run_dataset_llm_guidance_legacy(
    files: dict[str, str | Path],
    output_dir: str | Path,
    profile_reports: dict[str, dict] | None = None,
    pipeline: LLMGuidedPipeline | None = None,
    max_files: int = DEFAULT_MAX_FILES,
) -> dict[str, Any]:
    """Select, preprocess and re-profile one table before selecting the next."""
    if max_files < 1:
        raise ValueError("max_files must be positive")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_root = output / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    schema_map = build_global_schema_map(files)
    schema_path = run_root / "global_schema_map.json"
    _write_json(schema_path, schema_map)

    initial_profiles = {
        table: _compact_initial_profile(profile_reports[table])
        for table in sorted(files)
        if profile_reports and isinstance(profile_reports.get(table), dict)
    }
    initial_profiles_path = run_root / "profiling" / "initial_profile_summaries.json"
    _write_json(initial_profiles_path, initial_profiles)

    # The hosted Gemini/Groq router selects table order and is reused by the
    # hosted registered-action planner for every chunk.
    llm = pipeline or LLMGuidedPipeline()
    # Table selection and preprocessing can prefer different hosted providers.
    # Keep injected test/custom providers intact; production routers are split.
    preprocessing_provider = (
        ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER)
        if isinstance(llm.provider, ProviderRouter)
        else llm.provider
    )
    remaining = sorted(files)
    completed = []
    results = {}
    errors = {}
    reports_dir = run_root / "profiling"
    processing_dir = run_root / "sequential_preprocessing"
    reports_dir.mkdir(parents=True, exist_ok=True)
    processing_dir.mkdir(parents=True, exist_ok=True)

    for position in range(1, min(max_files, len(remaining)) + 1):
        try:
            decision = _select_next_file(
                llm, schema_map, remaining,
                [_compact_completed_profile(item) for item in completed],
                initial_profiles,
            )
        except Exception as exc:
            errors["__table_selection__"] = f"{type(exc).__name__}: {exc}"
            completed.append({
                "table": "__table_selection__",
                "status": "failed",
                "stage": "table_selection",
                "error": errors["__table_selection__"],
            })
            break
        table = decision["selected_file"]
        if table == "STOP":
            break
        source = Path(files[table])
        print(f"\nLLM file selection [{position}/{max_files}]: {table}")
        print(f"  Reason: {decision.get('rationale', '')}")
        before_profile = None
        try:
            before = read_prefix(source, PREFIX_ROWS)
            before_profile = _profile_prefix(table, before, "before_preprocessing")
            del before
            before_path = reports_dir / f"{table}_before_profile_20k.json"
            _write_json(before_path, before_profile)

            if not "".join(source.suffixes).lower().endswith((".csv", ".csv.gz")):
                raise ValueError("Sequential preprocessing currently supports CSV and CSV.GZ only")
            summary = run_csv_chunks(
                source,
                output_dir=processing_dir / table,
                chunksize=config.PREPROCESSING_CHUNK_SIZE,
                provider=preprocessing_provider,
                max_iterations=config.PREPROCESSING_MAX_ITERATIONS,
                allow_imputation=config.PREPROCESSING_ALLOW_IMPUTATION,
                max_rows=PREFIX_ROWS,
                context_metadata={"target_table": table, "global_schema_map": schema_map},
            )
            processed_path = Path(summary["output_file"])
            after_frame = pd.read_csv(processed_path, nrows=PREFIX_ROWS, low_memory=False)
            after_profile = _profile_prefix(table, after_frame, "after_preprocessing")
            del after_frame
            after_path = reports_dir / f"{table}_after_profile_20k.json"
            _write_json(after_path, after_profile)
            table_status = summary.get("status", "unknown")
            result = {
                "selected_file": table,
                "selection_rationale": decision.get("rationale", ""),
                "selection_provider": decision.get("provider"),
                "selection_model": decision.get("model"),
                "source_file": str(source),
                "before_profile": str(before_path),
                "preprocessing_report": summary["summary_report"],
                "processed_file": str(processed_path),
                "after_profile": str(after_path),
                "rows_processed": summary["rows_processed"],
                "chunks_processed": summary["chunks_processed"],
                "failed_chunks": summary.get("failed_chunks", 0),
                "chunk_schema_variation": summary.get("chunk_schema_variation", False),
                "status": table_status,
            }
            results[table] = result
            completed_item = {
                "table": table,
                "status": table_status,
                "selection_rationale": decision.get("rationale", ""),
                "selection_provider": decision.get("provider"),
                "selection_model": decision.get("model"),
                "post_profile": after_profile,
            }
            if table_status != "completed":
                table_error = (
                    f"Chunk processing status: {table_status}; "
                    f"failed_chunks={summary.get('failed_chunks', 0)}"
                )
                completed_item["error"] = table_error
                errors[table] = table_error
            completed.append(completed_item)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            errors[table] = error
            trace = traceback.format_exc()
            print(f"  Preprocessing failed for {table}: {error}")
            traceback.print_exc()
            completed.append({"table": table, "status": "failed", "selection_rationale": decision.get("rationale", ""), "selection_provider": decision.get("provider"), "selection_model": decision.get("model"), "error": error,
                              "traceback": trace, "pre_profile": before_profile})
        remaining.remove(table)

    report = {
        "workflow_version": "sequential-file-preprocessing-1.1",
        "run_id": run_id,
        "run_directory": str(run_root),
        "max_files": max_files,
        "files_selected": sum(1 for item in completed if item.get("table") != "__table_selection__"),
        "schema_map": str(schema_path),
        "initial_profile_summaries": str(initial_profiles_path),
        "preprocessing_row_limit": PREFIX_ROWS,
        "provider_preferences": {
            "table_selection": getattr(llm.provider, "preferred_provider", None),
            "preprocessing": getattr(preprocessing_provider, "preferred_provider", None),
        },
        "files": results,
        "errors": errors,
        "selection_order": [item["table"] for item in completed],
        "selection_history": completed,
        "remaining_files": remaining,
        "note": "Hosted LLM selects one table at a time using the global schema map, compact initial aggregate profiles, "
                "and completed post-profiles. Hosted Gemini/Groq planning selects at most one registered action per iteration; "
                "the local deterministic Python runtime validates, executes, and re-profiles after each committed action. "
                "Preprocessing is limited to the same first-row prefix as profiling. Source files are never overwritten.",
    }
    guidance_dir = output / "guidance"
    archived_report_path = guidance_dir / "runs" / f"sequential_run_{run_id}.json"
    latest_report_path = guidance_dir / "sequential_run_report.json"
    report["run_report"] = str(archived_report_path)
    report["latest_run_report"] = str(latest_report_path)
    _write_json(archived_report_path, report)
    _write_json(latest_report_path, report)
    return report



def run_dataset_llm_guidance(
    files: dict[str, str | Path],
    output_dir: str | Path,
    profile_reports: dict[str, dict] | None = None,
    pipeline: LLMGuidedPipeline | None = None,
    max_files: int = DEFAULT_MAX_FILES,
) -> dict[str, Any]:
    """Run the LangGraph-orchestrated one-plan-per-table preprocessing workflow."""
    from orchestration.runner import run_langgraph_dataset_workflow

    return run_langgraph_dataset_workflow(
        files=files,
        output_dir=output_dir,
        profile_reports=profile_reports,
        pipeline=pipeline,
        max_files=max_files,
    )
