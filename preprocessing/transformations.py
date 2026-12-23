"""Conservative, non-destructive preprocessing transformations for EHR tables.

Every operation returns a copied DataFrame. Source columns are retained; operations
that change representation write to explicitly named derived columns. No rows are
deleted and no source clinical values are overwritten.
"""
from __future__ import annotations

from typing import Any
from datetime import datetime, timezone
from pathlib import Path
import json
import math

import pandas as pd


def _result(frame: pd.DataFrame, summary: str, changed: int = 0, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "committed",
        "summary": summary,
        "changed_records": int(changed),
        "archived_records": 0,
        "dataset": frame,
        "details": details or {},
    }


def _is_identifier_column(name: str) -> bool:
    token = "".join(ch for ch in str(name).casefold() if ch.isalnum())
    parts = str(name).casefold().replace("-", "_").split("_")
    known_compact_ids = {"id", "subjectid", "patientid", "hadmid", "stayid", "visitid", "encounterid", "rowid", "itemid", "caregiverid", "orderid", "transferid", "specimenid", "labeventid", "microeventid"}
    return token in known_compact_ids or any(part in {"id", "identifier", "key"} for part in parts)


def _is_temporal_column(name: str) -> bool:
    token = "".join(ch for ch in str(name).casefold() if ch.isalnum())
    return any(term in token for term in ("time", "date", "dob", "died", "charttime", "storetime", "intime", "outtime"))


def _is_protected_column(name: str) -> bool:
    return _is_identifier_column(name) or _is_temporal_column(name)


def _columns(frame: pd.DataFrame, values: Any, action: str) -> list[str]:
    if not isinstance(values, list) or not values or any(not isinstance(value, str) for value in values):
        raise ValueError(f"{action} requires a non-empty columns list.")
    if len(values) != len(set(values)):
        raise ValueError(f"{action} columns must be unique.")
    missing = [value for value in values if value not in frame.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {missing}")
    protected = [value for value in values if _is_protected_column(value)]
    if protected:
        raise ValueError(f"Protected identifier/time columns cannot be transformed: {protected}")
    return list(values)


def _source_column(frame: pd.DataFrame, parameters: dict[str, Any], *, allow_protected: bool = False) -> str:
    column = parameters.get("column")
    if not isinstance(column, str) or column not in frame.columns:
        raise ValueError("parameters.column must name an existing column.")
    if _is_identifier_column(column):
        raise ValueError(f"Identifier/key columns cannot be transformed: {column}")
    if _is_temporal_column(column) and not allow_protected:
        raise ValueError(f"Temporal columns cannot be transformed by this operation: {column}")
    if allow_protected and not _is_temporal_column(column):
        raise ValueError(f"Datetime parsing is restricted to explicitly named temporal columns: {column}")
    return column


def _derived_name(frame: pd.DataFrame, source: str, requested: Any, suffix: str) -> str:
    name = requested if requested is not None else f"{source}__{suffix}"
    if not isinstance(name, str) or not name.strip():
        raise ValueError("output_column must be a non-empty string.")
    if name in frame.columns:
        raise ValueError(f"Derived output column already exists: {name}")
    if _is_identifier_column(name):
        raise ValueError(f"Derived output cannot use a protected identifier/key name: {name}")
    return name


def _archive_values(
    frame: pd.DataFrame,
    mask: pd.Series,
    *,
    archive_dir: str | Path,
    run_id: str,
    action_id: str,
    column: str,
    replacement: Any,
    reason: str,
) -> int:
    """Append original values for any future in-place transformation."""
    count = int(mask.sum())
    if not count:
        return 0
    root = Path(archive_dir) / "preprocessing_audit"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{run_id}_changes.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        for position in range(len(frame)):
            if bool(mask.iloc[position]):
                value = frame[column].iloc[position]
                record = {
                    "run_id": run_id,
                    "action_id": action_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "row_position": position,
                    "index_label": str(frame.index[position]),
                    "column": column,
                    "original_value": None if pd.isna(value) else str(value),
                    "replacement_value": replacement,
                    "reason": reason,
                }
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return count


def add_missingness_indicators(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    columns = _columns(frame, parameters.get("columns"), "add_missingness_indicators")
    output = frame.copy(deep=True)
    details = {}
    for column in columns:
        name = f"{column}__missing"
        if name in output.columns:
            raise ValueError(f"Missingness indicator already exists: {name}")
        output[name] = output[column].isna().astype("int8")
        details[column] = {"indicator_column": name, "missing_count": int(output[name].sum())}
    return _result(output, f"Added missingness indicators for {len(columns)} column(s); source values unchanged.", sum(x["missing_count"] for x in details.values()), {"columns": details})


def normalize_whitespace(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    columns = _columns(frame, parameters.get("columns"), "normalize_whitespace")
    output = frame.copy(deep=True)
    details = {}
    total = 0
    for column in columns:
        if not (pd.api.types.is_object_dtype(frame[column]) or pd.api.types.is_string_dtype(frame[column])):
            raise ValueError(f"Whitespace normalization requires text columns: {column}")
        name = f"{column}__trimmed"
        if name in output.columns:
            raise ValueError(f"Derived output column already exists: {name}")
        source = frame[column].astype("string")
        normalized = source.str.replace(r"\s+", " ", regex=True).str.strip()
        changed = (source != normalized).fillna(False)
        output[name] = normalized
        count = int(changed.sum())
        total += count
        details[column] = {"output_column": name, "changed_values": count}
    return _result(output, "Created whitespace-normalized derived columns; original text retained.", total, {"columns": details})


def standardize_categories(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    column = _source_column(frame, parameters)
    mapping = parameters.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("standardize_categories requires an explicit non-empty mapping object.")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in mapping.items()):
        raise ValueError("Category mapping keys and values must be strings.")
    output_name = _derived_name(frame, column, parameters.get("output_column"), "standardized")
    source = frame[column].astype("string")
    mapped = source.map(mapping)
    output = frame.copy(deep=True)
    output[output_name] = mapped.where(mapped.notna(), source)
    changed = int((source != output[output_name]).fillna(False).sum())
    unmapped = sorted(str(value) for value in source.dropna().unique() if str(value) not in mapping)
    return _result(output, f"Created explicitly mapped category column {output_name}; source categories retained.", changed, {
        "source_column": column,
        "output_column": output_name,
        "mapping": mapping,
        "unmapped_categories_preserved": unmapped,
        "changed_values": changed,
    })


def parse_datetime_column(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    column = _source_column(frame, parameters, allow_protected=True)
    date_format = parameters.get("format")
    if not isinstance(date_format, str) or not date_format:
        raise ValueError("parse_datetime_column requires an explicit strptime format; format inference is disabled.")
    output_name = _derived_name(frame, column, parameters.get("output_column"), "parsed_datetime")
    parsed = pd.to_datetime(frame[column], format=date_format, errors="coerce")
    invalid = frame[column].notna() & parsed.isna()
    output = frame.copy(deep=True)
    output[output_name] = parsed
    return _result(output, f"Created parsed datetime column {output_name}; source timestamps retained.", int(parsed.notna().sum()), {
        "source_column": column,
        "output_column": output_name,
        "format": date_format,
        "parsed_count": int(parsed.notna().sum()),
        "invalid_non_null_count": int(invalid.sum()),
    })


def coerce_numeric_column(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    column = _source_column(frame, parameters)
    output_name = _derived_name(frame, column, parameters.get("output_column"), "numeric")
    parsed = pd.to_numeric(frame[column], errors="coerce")
    invalid = frame[column].notna() & parsed.isna()
    output = frame.copy(deep=True)
    output[output_name] = parsed
    flag_name = f"{output_name}__parse_failed"
    if flag_name in output.columns:
        raise ValueError(f"Parse-failure indicator already exists: {flag_name}")
    output[flag_name] = invalid.astype("int8")
    return _result(output, f"Created numeric derivative {output_name} and parse-failure indicator; source values retained.", int(parsed.notna().sum()), {
        "source_column": column,
        "output_column": output_name,
        "parse_failure_column": flag_name,
        "parsed_count": int(parsed.notna().sum()),
        "invalid_non_null_count": int(invalid.sum()),
    })


def convert_units(frame: pd.DataFrame, *, parameters: dict[str, Any], **kwargs) -> dict[str, Any]:
    column = _source_column(frame, parameters)
    factor = parameters.get("factor")
    offset = parameters.get("offset", 0.0)
    source_unit = parameters.get("source_unit")
    target_unit = parameters.get("target_unit")
    if (not isinstance(factor, (int, float)) or isinstance(factor, bool) or not math.isfinite(float(factor))
            or not isinstance(offset, (int, float)) or isinstance(offset, bool) or not math.isfinite(float(offset))):
        raise ValueError("convert_units requires finite numeric factor and offset.")
    if factor == 0 or not isinstance(source_unit, str) or not source_unit or not isinstance(target_unit, str) or not target_unit:
        raise ValueError("convert_units requires non-zero factor and explicit source_unit and target_unit.")
    if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
        raise ValueError("Unit conversion requires an existing numeric, non-boolean source column.")
    output_name = _derived_name(frame, column, parameters.get("output_column"), "converted")
    output = frame.copy(deep=True)
    output[output_name] = frame[column] * float(factor) + float(offset)
    return _result(output, f"Created {target_unit} derivative from {source_unit}; original measurements retained.", int(frame[column].notna().sum()), {
        "source_column": column,
        "output_column": output_name,
        "source_unit": source_unit,
        "target_unit": target_unit,
        "factor": float(factor),
        "offset": float(offset),
        "converted_non_null_count": int(frame[column].notna().sum()),
    })


def build_transformation_actions():
    """Return ActionSpecs and handlers for the new preprocessing operations."""
    from preprocessing.agent import ActionSpec

    specs = [
        ActionSpec(
            "add_missingness_indicators", "rule",
            "Add binary missingness indicators without changing source columns.",
            parameter_schema={"type": "object", "required": ["columns"], "properties": {"columns": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, "additionalProperties": False},
        ),
        ActionSpec(
            "normalize_whitespace", "rule",
            "Create trimmed/collapsed-whitespace derivatives for text columns; never overwrite source text.",
            parameter_schema={"type": "object", "required": ["columns"], "properties": {"columns": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, "additionalProperties": False},
        ),
        ActionSpec(
            "standardize_categories", "rule",
            "Create a derived category column using an explicit mapping; unmapped categories are preserved. Requires human approval.",
            risk="review", requires_approval=True,
            parameter_schema={"type": "object", "required": ["column", "mapping"], "properties": {"column": {"type": "string"}, "mapping": {"type": "object", "additionalProperties": {"type": "string"}}, "output_column": {"type": "string"}}, "additionalProperties": False},
        ),
        ActionSpec(
            "parse_datetime_column", "rule",
            "Parse a datetime column into a derived column using an explicit format; preserve source timestamps.",
            parameter_schema={"type": "object", "required": ["column", "format"], "properties": {"column": {"type": "string"}, "format": {"type": "string"}, "output_column": {"type": "string"}}, "additionalProperties": False},
        ),
        ActionSpec(
            "coerce_numeric_column", "rule",
            "Create a numeric derivative and parse-failure flag without overwriting source values.",
            parameter_schema={"type": "object", "required": ["column"], "properties": {"column": {"type": "string"}, "output_column": {"type": "string"}}, "additionalProperties": False},
        ),
        ActionSpec(
            "convert_units", "rule",
            "Create a converted measurement derivative using explicit units and affine conversion; requires human approval.",
            risk="review", requires_approval=True,
            parameter_schema={"type": "object", "required": ["column", "factor", "source_unit", "target_unit"], "properties": {"column": {"type": "string"}, "factor": {"type": "number"}, "offset": {"type": "number"}, "source_unit": {"type": "string"}, "target_unit": {"type": "string"}, "output_column": {"type": "string"}}, "additionalProperties": False},
        ),
    ]
    handlers = {
        "add_missingness_indicators": add_missingness_indicators,
        "normalize_whitespace": normalize_whitespace,
        "standardize_categories": standardize_categories,
        "parse_datetime_column": parse_datetime_column,
        "coerce_numeric_column": coerce_numeric_column,
        "convert_units": convert_units,
    }
    return specs, handlers
