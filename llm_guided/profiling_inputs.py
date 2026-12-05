from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd

PREFIX_ROWS = 20_000

def read_source_prefix(path: str | Path, rows: int = PREFIX_ROWS) -> pd.DataFrame:
    """Read first N data rows in source order, or all rows if shorter."""
    path = Path(path)
    if rows <= 0:
        raise ValueError("rows must be positive")
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, nrows=rows, low_memory=False)
    if suffixes.endswith(".json"):
        return pd.read_json(path, lines=True, nrows=rows)
    raise ValueError(f"Unsupported prefix input: {path.name}")

def _column_schema(frame: pd.DataFrame) -> list[dict[str, Any]]:
    result = []
    for name in frame.columns:
        series = frame[name]
        non_null = series.dropna()
        examples = [str(v)[:80] for v in non_null.astype(str).drop_duplicates().head(3)]
        result.append({"name": str(name), "physical_dtype": str(series.dtype),
            "nullable_in_prefix": bool(series.isna().any()),
            "non_null_count_in_prefix": int(series.notna().sum()),
            "distinct_count_in_prefix": int(series.nunique(dropna=True)), "examples": examples})
    return result

def build_dataset_schema_map(files: dict[str, str | Path], output_path: str | Path,
                             prefix_rows: int = PREFIX_ROWS) -> dict:
    """Create one compact inventory for all discovered files."""
    tables = []
    for table_name, source_path in sorted(files.items()):
        frame = read_source_prefix(source_path, prefix_rows)
        tables.append({"table": table_name, "source_file": Path(source_path).name,
            "source_rows_inspected": len(frame), "prefix_limit": prefix_rows,
            "columns": _column_schema(frame)})
    payload = {"schema_map_version": "1.0",
        "sampling": {"strategy": "deterministic_source_prefix", "rows_per_file_max": prefix_rows,
            "random_sampling": False, "note": "Each file starts at its first data row."},
        "tables": tables, "relationships": [],
        "relationship_note": "Add relationships only when supported by profiling key evidence."}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload

def compact_profile_report(report: dict, schema_map: dict | None = None) -> dict:
    table = report.get("dataset", {}).get("table_name")
    compact = {"report_version": report.get("report_version"), "dataset": report.get("dataset", {}),
        "columns": report.get("columns", {}), "keys": report.get("keys", {}),
        "summary": report.get("summary", {})}
    if schema_map:
        compact["dataset_schema_map"] = {
            "tables": [{"table": t["table"], "columns": [c["name"] for c in t["columns"]]}
                       for t in schema_map.get("tables", [])],
            "relationships": schema_map.get("relationships", []), "current_table": table}
    return compact
