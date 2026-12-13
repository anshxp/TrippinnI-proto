"""CSV ingestion helpers that preserve semantically categorical code values."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

# ICD diagnosis/procedure codes are identifiers, not quantities. Reading them
# through pandas' numeric inference strips significant leading zeroes.
_ICD_CODE_COLUMN = re.compile(r"^icd(?:9|10)?_?code$", re.IGNORECASE)


def code_column_dtype_map(columns: Iterable[object]) -> dict[str, str]:
    """Return explicit string dtypes for known code/identifier columns."""
    return {
        str(column): "string"
        for column in columns
        if _ICD_CODE_COLUMN.fullmatch(str(column).strip())
    }


def csv_dtype_overrides(path: str | Path) -> dict[str, str]:
    """Inspect only the CSV header and return safe dtype overrides."""
    columns = pd.read_csv(Path(path), nrows=0).columns
    return code_column_dtype_map(columns)


def read_csv_preserving_codes(path: str | Path, **kwargs):
    """Read a CSV while preventing numeric inference of ICD code columns."""
    dtype = dict(kwargs.pop("dtype", {}) or {})
    dtype.update(csv_dtype_overrides(path))
    return pd.read_csv(Path(path), dtype=dtype or None, **kwargs)
