from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from llm_guided.pipeline import LLMGuidedPipeline

PREFIX_ROWS = 20_000


def read_prefix(path: str | Path, rows: int = PREFIX_ROWS) -> pd.DataFrame:
    """Read exactly the first N data rows in source order (or all if shorter)."""
    source = Path(path)
    if rows <= 0:
        raise ValueError("rows must be a positive integer")
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        return pd.read_csv(source, nrows=rows, low_memory=False)
    if source.suffix.lower() == ".json":
        return pd.read_json(source, lines=True, nrows=rows)
    raise ValueError(f"Unsupported LLM-guided source format: {source.name}")


def read_schema_columns(path: str | Path) -> list[str]:
    """Read only the source schema; do not consume 20k rows for the inventory."""
    source = Path(path)
    suffixes = "".join(source.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        columns = pd.read_csv(source, nrows=0).columns
    elif source.suffix.lower() == ".json":
        columns = pd.read_json(source, lines=True, nrows=1).columns
    else:
        raise ValueError(f"Unsupported LLM-guided source format: {source.name}")
    return [str(column) for column in columns]


def build_global_schema_map(files: dict[str, str | Path]) -> dict[str, Any]:
    """Return the deliberately minimal, dataset-wide file/column inventory."""
    entries = []
    for table_name, source_path in sorted(files.items()):
        entries.append({
            "file_name": Path(source_path).name,
            "columns": read_schema_columns(source_path),
        })
    return {"files": entries}


def _profile_prefix(table_name: str, frame: pd.DataFrame) -> dict[str, Any]:
    """Create aggregate-only evidence from the first 20k rows; never include rows."""
    columns: dict[str, Any] = {}
    row_count = len(frame)
    for name in frame.columns:
        series = frame[name]
        non_null = series.dropna()
        item: dict[str, Any] = {
            "physical_dtype": str(series.dtype),
            "row_count": row_count,
            "null_count": int(series.isna().sum()),
            "null_percentage": round(float(series.isna().mean() * 100), 4) if row_count else 0.0,
            "distinct_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                quantiles = numeric.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
                item["numeric_summary"] = {
                    "min": float(numeric.min()),
                    "p01": float(quantiles.loc[0.01]),
                    "p25": float(quantiles.loc[0.25]),
                    "median": float(quantiles.loc[0.5]),
                    "p75": float(quantiles.loc[0.75]),
                    "p99": float(quantiles.loc[0.99]),
                    "max": float(numeric.max()),
                }
        columns[str(name)] = item
    return {
        "report_version": "llm-guided-prefix-1.0",
        "dataset": {
            "table_name": table_name,
            "source_rows_inspected": row_count,
            "sampling": "deterministic_first_20000_rows_or_all_if_shorter",
        },
        "columns": columns,
    }


def _relationship_evidence(profile_reports: dict[str, dict]) -> list[dict[str, Any]]:
    """Expose only key-detector evidence; never infer relationships from names alone."""
    relationships = []
    for table, report in sorted(profile_reports.items()):
        keys = report.get("keys", {})
        for key in keys.get("primary_keys", []) or []:
            relationships.append({"table": table, "key_type": "primary_key_candidate", "evidence": key})
        for key in keys.get("foreign_keys", []) or []:
            relationships.append({"table": table, "key_type": "foreign_key_candidate", "evidence": key})
    return relationships


def run_dataset_llm_guidance(
    files: dict[str, str | Path],
    output_dir: str | Path,
    profile_reports: dict[str, dict] | None = None,
    pipeline: LLMGuidedPipeline | None = None,
) -> dict[str, Any]:
    """Build the global schema map first, then run four prompts per file."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    schema_map = build_global_schema_map(files)
    schema_path = output / "global_schema_map.json"
    temporary = schema_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(schema_map, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(schema_path)

    # Key evidence is separate from the schema map: that report remains strictly
    # file names plus column names, as requested.
    relationship_evidence = _relationship_evidence(profile_reports or {})
    provider_error = None
    try:
        llm = pipeline or LLMGuidedPipeline()
    except Exception as exc:
        # Profiling artifacts should still be produced when API keys are not
        # configured yet; only the remote analysis stage is skipped.
        llm = None
        provider_error = f"{type(exc).__name__}: {exc}"
    reports_dir = output / "profiling"
    guidance_dir = output / "guidance"
    reports_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    errors = {}

    for table_name, source_path in sorted(files.items()):
        try:
            frame = read_prefix(source_path, PREFIX_ROWS)
            profile = _profile_prefix(table_name, frame)
            del frame

            profile_path = reports_dir / f"{table_name}_profile_20k.json"
            profile_tmp = profile_path.with_suffix(".tmp")
            profile_tmp.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
            profile_tmp.replace(profile_path)

            if llm is None:
                errors[table_name] = provider_error or "LLM provider is not configured"
                continue

            artifact = llm.analyze_file(
                profile_report=profile,
                output_dir=guidance_dir,
                schema_map=schema_map,
                relationship_evidence=relationship_evidence,
            )
            results[table_name] = {
                "profile_report": str(profile_path),
                "guidance_report": str(guidance_dir / f"{table_name}_llm_guidance.json"),
                "tasks_completed": list(artifact["tasks"]),
            }
        except Exception as exc:
            # A quota/provider/response failure for one file must not prevent
            # later files from receiving their own bounded analysis attempt.
            errors[table_name] = f"{type(exc).__name__}: {exc}"

    return {
        "schema_map": str(schema_path),
        "files_analyzed": len(results),
        "files": results,
        "errors": errors,
    }
