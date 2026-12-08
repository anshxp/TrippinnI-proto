from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

import config
from llm_guided.pipeline import LLMGuidedPipeline
from preprocessing.csv_runtime import run_csv_chunks

PREFIX_ROWS = config.PROFILE_MAX_ROWS
DEFAULT_MAX_FILES = 5


def read_prefix(path: str | Path, rows: int = PREFIX_ROWS) -> pd.DataFrame:
    source = Path(path)
    if rows <= 0:
        raise ValueError("rows must be positive")
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        return pd.read_csv(source, nrows=rows, low_memory=False)
    if source.suffix.lower() == ".json":
        return pd.read_json(source, lines=True, nrows=rows)
    raise ValueError(f"Unsupported source format: {source.name}")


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


def _profile_prefix(table: str, frame: pd.DataFrame, stage: str) -> dict[str, Any]:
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
        if pd.api.types.is_numeric_dtype(series):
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
        "dataset": {"table_name": table, "source_rows_inspected": count,
                    "sampling": f"first_{PREFIX_ROWS}_source_rows_or_all_if_shorter"},
        "columns": columns,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def _compact_initial_profile(report: dict[str, Any]) -> dict[str, Any]:
    """Keep only aggregate profile metadata; never forward sampled/raw values."""
    dataset = report.get("dataset", {}) if isinstance(report, dict) else {}
    summary = report.get("summary", {}) if isinstance(report, dict) else {}
    columns = report.get("columns", {}) if isinstance(report, dict) else {}
    safe_dataset_fields = (
        "table_name", "rows", "columns", "memory_usage_mb", "duplicate_rows",
        "duplicate_percentage", "missing_cells", "missing_percentage",
        "complete_rows", "complete_row_percentage", "numeric_columns",
        "categorical_columns", "datetime_columns", "boolean_columns",
    )
    safe_column_fields = (
        "pandas_dtype", "semantic_type", "validation_type", "unique_values",
        "cardinality_ratio", "null_count", "null_percentage", "all_null",
    )
    compact_columns = {
        str(name): {
            key: value for key, value in details.items()
            if key in safe_column_fields
        }
        for name, details in columns.items()
        if isinstance(details, dict)
    }
    return {
        "dataset": {key: dataset[key] for key in safe_dataset_fields if key in dataset},
        "summary": {
            key: value for key, value in summary.items()
            if key in {
                "column_count", "missing_columns", "all_null_columns",
                "high_cardinality_columns", "candidate_primary_key_count",
                "candidate_foreign_key_count",
            }
        },
        "columns": compact_columns,
    }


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
    raw = llm.provider.generate_json_validated(prompt, expected_task="file_selection")
    result = json.loads(raw)
    selected = result.get("selected_file")
    if selected != "STOP" and selected not in remaining:
        raise ValueError(f"LLM selected unknown/already completed table: {selected!r}")
    return result


def run_dataset_llm_guidance(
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
    schema_map = build_global_schema_map(files)
    schema_path = output / "global_schema_map.json"
    _write_json(schema_path, schema_map)

    initial_profiles = {
        table: _compact_initial_profile(profile_reports[table])
        for table in sorted(files)
        if profile_reports and isinstance(profile_reports.get(table), dict)
    }
    initial_profiles_path = output / "profiling" / "initial_profile_summaries.json"
    _write_json(initial_profiles_path, initial_profiles)

    # Hosted LLM chooses table order. The local registered-action planner
    # executes each file's profile -> action -> re-profile loop.
    llm = pipeline or LLMGuidedPipeline()
    remaining = sorted(files)
    completed = []
    results = {}
    errors = {}
    reports_dir = output / "profiling"
    processing_dir = output / "sequential_preprocessing"
    reports_dir.mkdir(parents=True, exist_ok=True)
    processing_dir.mkdir(parents=True, exist_ok=True)

    for position in range(1, min(max_files, len(remaining)) + 1):
        decision = _select_next_file(llm, schema_map, remaining, completed, initial_profiles)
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
                model=config.PREPROCESSING_MODEL,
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
            result = {
                "selected_file": table,
                "selection_rationale": decision.get("rationale", ""),
                "source_file": str(source),
                "before_profile": str(before_path),
                "preprocessing_report": summary["summary_report"],
                "processed_file": str(processed_path),
                "after_profile": str(after_path),
                "rows_processed": summary["rows_processed"],
                "chunks_processed": summary["chunks_processed"],
                "status": "processed",
            }
            results[table] = result
            completed.append({"table": table, "status": "processed", "selection_rationale": decision.get("rationale", ""), "post_profile": after_profile})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            errors[table] = error
            completed.append({"table": table, "status": "failed", "selection_rationale": decision.get("rationale", ""), "error": error,
                              "pre_profile": before_profile})
        remaining.remove(table)

    report = {
        "workflow_version": "sequential-file-preprocessing-1.0",
        "max_files": max_files,
        "files_selected": len(results) + len(errors),
        "schema_map": str(schema_path),
        "initial_profile_summaries": str(initial_profiles_path),
        "preprocessing_row_limit": PREFIX_ROWS,
        "files": results,
        "errors": errors,
        "selection_order": [item["table"] for item in completed],
        "selection_history": completed,
        "remaining_files": remaining,
        "note": "Hosted LLM selects one table at a time using the global schema map, compact initial aggregate profiles, "
                "and completed post-profiles. Local registered-action planner profiles each chunk, executes at "
                "most one permitted action per iteration, and re-profiles after every committed action. "
                "Preprocessing is limited to the same first-row prefix as profiling. Source files are never overwritten.",
    }
    report_path = output / "guidance" / "sequential_run_report.json"
    _write_json(report_path, report)
    report["run_report"] = str(report_path)
    return report
