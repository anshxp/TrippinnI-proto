"""CSV ingestion helpers that preserve healthcare code identifiers as strings."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def code_column_dtypes(path: str | Path) -> dict[str, str]:
    """Return explicit string dtypes for code-like columns in a CSV header."""
    source = Path(path)
    columns = pd.read_csv(source, nrows=0).columns
    overrides: dict[str, str] = {}
    for column in columns:
        name = str(column).strip().casefold()
        if name == "code" or name.endswith("_code") or name in {
            "icd", "icd9", "icd10",
        }:
            overrides[str(column)] = "string"
    return overrides


def read_csv_prefix(path: str | Path, rows: int) -> pd.DataFrame:
    """Read a bounded CSV prefix without coercing code identifiers to numbers."""
    if rows <= 0:
        raise ValueError("rows must be positive")
    source = Path(path)
    return pd.read_csv(
        source,
        nrows=rows,
        low_memory=False,
        dtype=code_column_dtypes(source),
    )
