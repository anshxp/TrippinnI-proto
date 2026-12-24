"""Conservative clinical data-quality validators.

Diagnostics and flag-only transformations for structured EHR data. These functions
never delete rows, overwrite source fields, infer clinical absence, or silently
repair ambiguous values. Cross-table validators are pure helpers intended to be
called by the table-loading/orchestration layer with explicitly loaded tables.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def _report(summary: str, details: dict[str, Any], changed: int = 0) -> dict[str, Any]:
    return {
        "status": "committed",
        "summary": summary,
        "changed_records": int(changed),
        "archived_records": 0,
        "dataset": None,
        "details": details,
    }


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {missing}")


def profile_missingness_patterns(
    frame: pd.DataFrame, *, columns: Sequence[str] | None = None,
    subgroup_columns: Sequence[str] | None = None, **kwargs: Any,
) -> dict[str, Any]:
    """Report missingness co-occurrence and subgroup rates; never infer MCAR/MAR/MNAR."""
    selected = list(columns) if columns is not None else list(frame.columns)
    groups = list(subgroup_columns or [])
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("columns must be non-empty and unique.")
    _require_columns(frame, [*selected, *groups])
    missing = frame[selected].isna()
    rates = {c: float(missing[c].mean()) if len(frame) else 0.0 for c in selected}
    pairs: dict[str, float] = {}
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            pairs[f"{left}|{right}"] = float((missing[left] & missing[right]).mean()) if len(frame) else 0.0
    patterns = Counter(tuple(row) for row in missing.astype("int8").itertuples(index=False, name=None))
    top_patterns = [
        {"missing_mask": list(mask), "count": int(count), "fraction": float(count / len(frame)) if len(frame) else 0.0}
        for mask, count in patterns.most_common(20)
    ]
    subgroup_rates: dict[str, Any] = {}
    for group in groups:
        grouped = {}
        # Include null subgroup membership explicitly rather than dropping it.
        for value, positions in frame.groupby(group, dropna=False, sort=False).indices.items():
            label = "<NULL>" if pd.isna(value) else str(value)
            grouped[label] = {
                c: float(missing.iloc[list(positions)][c].mean()) if len(positions) else 0.0
                for c in selected
            }
        subgroup_rates[group] = grouped
    return _report(
        "Missingness patterns profiled. Observed associations do not establish MCAR, MAR or MNAR.",
        {"rows": len(frame), "columns": selected, "missing_fraction": rates,
         "pairwise_co_missing_fraction": pairs, "top_patterns": top_patterns,
         "subgroup_missing_fraction": subgroup_rates,
         "interpretation_limit": "No missingness mechanism is inferred."},
    )


def validate_schema(
    frame: pd.DataFrame, *, required_columns: Sequence[str],
    expected_dtypes: Mapping[str, str] | None = None, **kwargs: Any,
) -> dict[str, Any]:
    """Validate required fields and declared logical dtypes without coercion."""
    if not isinstance(required_columns, (list, tuple)) or len(required_columns) != len(set(required_columns)):
        raise ValueError("required_columns must be a unique list.")
    missing = [c for c in required_columns if c not in frame.columns]
    dtype_results: dict[str, Any] = {}
    for column, expected in (expected_dtypes or {}).items():
        if column not in frame.columns:
            dtype_results[column] = {"expected": expected, "actual": None, "valid": False, "reason": "column_missing"}
            continue
        actual = frame[column].dtype
        if expected == "numeric":
            valid = pd.api.types.is_numeric_dtype(actual) and not pd.api.types.is_bool_dtype(actual)
        elif expected == "integer":
            valid = pd.api.types.is_integer_dtype(actual) and not pd.api.types.is_bool_dtype(actual)
        elif expected == "string":
            valid = pd.api.types.is_string_dtype(actual) or pd.api.types.is_object_dtype(actual)
        elif expected == "datetime":
            valid = pd.api.types.is_datetime64_any_dtype(actual)
        elif expected == "boolean":
            valid = pd.api.types.is_bool_dtype(actual)
        else:
            raise ValueError(f"Unsupported logical dtype {expected!r} for {column!r}.")
        dtype_results[column] = {"expected": expected, "actual": str(actual), "valid": bool(valid)}
    invalid_types = [c for c, result in dtype_results.items() if not result["valid"]]
    return _report("Schema validation completed without coercing source data.",
                   {"missing_required_columns": missing, "dtype_checks": dtype_results,
                    "valid": not missing and not invalid_types})


def validate_primary_key(
    frame: pd.DataFrame, *, columns: Sequence[str], allow_null: bool = False, **kwargs: Any,
) -> dict[str, Any]:
    """Check key nullability and uniqueness; never deduplicate or alter keys."""
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("columns must be a non-empty unique key definition.")
    _require_columns(frame, columns)
    null_mask = frame[list(columns)].isna().any(axis=1)
    duplicate_mask = frame.duplicated(subset=list(columns), keep=False) & ~null_mask
    return _report("Primary-key integrity checked; no rows or identifiers changed.",
                   {"key_columns": list(columns), "null_key_rows": int(null_mask.sum()),
                    "duplicate_key_rows": int(duplicate_mask.sum()),
                    "duplicate_key_groups": int(frame.loc[duplicate_mask, list(columns)].drop_duplicates().shape[0]),
                    "valid": (allow_null or not bool(null_mask.any())) and not bool(duplicate_mask.any())})


def validate_foreign_key(
    child: pd.DataFrame, parent: pd.DataFrame, *, child_columns: Sequence[str],
    parent_columns: Sequence[str], allow_null: bool = True, **kwargs: Any,
) -> dict[str, Any]:
    """Validate an explicitly declared single/composite FK against a parent table."""
    if not child_columns or len(child_columns) != len(parent_columns) or len(set(child_columns)) != len(child_columns):
        raise ValueError("Foreign-key definitions must have equally sized, non-empty column lists.")
    _require_columns(child, child_columns)
    _require_columns(parent, parent_columns)
    parent_keys = parent[list(parent_columns)].dropna().drop_duplicates()
    child_keys = child[list(child_columns)]
    null_mask = child_keys.isna().any(axis=1)
    candidates = child_keys.loc[~null_mask].copy()
    candidates.columns = parent_keys.columns
    parent_index = pd.MultiIndex.from_frame(parent_keys)
    child_index = pd.MultiIndex.from_frame(candidates)
    orphan_mask = ~child_index.isin(parent_index)
    return _report("Foreign-key integrity checked; no records or keys changed.",
                   {"child_columns": list(child_columns), "parent_columns": list(parent_columns),
                    "null_reference_rows": int(null_mask.sum()), "orphan_reference_rows": int(orphan_mask.sum()),
                    "valid": (allow_null or not bool(null_mask.any())) and not bool(orphan_mask.any())})


def validate_numeric_bounds(
    frame: pd.DataFrame, *, bounds: Mapping[str, Mapping[str, float]], **kwargs: Any,
) -> dict[str, Any]:
    """Flag values outside explicit, source-approved bounds; no generic clinical ranges."""
    if not isinstance(bounds, Mapping) or not bounds:
        raise ValueError("bounds must be a non-empty mapping of column to min/max.")
    _require_columns(frame, list(bounds))
    results: dict[str, Any] = {}
    for column, limits in bounds.items():
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError(f"Bounds validation requires numeric non-boolean column: {column}")
        if not isinstance(limits, Mapping) or not ({"min", "max"} & set(limits)):
            raise ValueError(f"Column {column} requires at least one explicit min/max bound.")
        lower, upper = limits.get("min"), limits.get("max")
        if lower is not None and (not isinstance(lower, (int, float)) or isinstance(lower, bool) or not np.isfinite(lower)):
            raise ValueError(f"Non-finite minimum for {column}.")
        if upper is not None and (not isinstance(upper, (int, float)) or isinstance(upper, bool) or not np.isfinite(upper)):
            raise ValueError(f"Non-finite maximum for {column}.")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"Minimum exceeds maximum for {column}.")
        bad = frame[column].notna() & ((frame[column] < lower) if lower is not None else False)
        if upper is not None:
            bad |= frame[column].notna() & (frame[column] > upper)
        results[column] = {"flagged_rows": int(bad.sum()), "bounds": {"min": lower, "max": upper}}
    return _report("Explicit-bound validation completed; values were not clipped or removed.",
                   {"columns": results, "bounds_source": "caller-supplied; must be clinically/source validated"})


def flag_mad_outliers(
    frame: pd.DataFrame, *, columns: Sequence[str], threshold: float = 3.5, **kwargs: Any,
) -> dict[str, Any]:
    """Add robust modified-z-score flags using median absolute deviation."""
    if not columns or len(columns) != len(set(columns)) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("columns must be unique/non-empty and threshold must be positive and finite.")
    _require_columns(frame, columns)
    output = frame.copy(deep=True)
    details: dict[str, Any] = {}
    total = 0
    for column in columns:
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError(f"MAD outlier detection requires numeric non-boolean column: {column}")
        median = series.median()
        mad = (series - median).abs().median()
        name = f"{column}__mad_outlier_flag"
        if name in output.columns:
            raise ValueError(f"Output flag already exists: {name}")
        if pd.isna(mad) or mad == 0:
            flags = pd.Series(False, index=frame.index)
            degenerate = True
        else:
            modified_z = 0.6744897501960817 * (series - median) / mad
            flags = (modified_z.abs() > threshold).fillna(False)
            degenerate = False
        output[name] = flags.astype("bool")
        count = int(flags.sum())
        total += count
        details[column] = {"flag_column": name, "flagged_rows": count, "median": None if pd.isna(median) else float(median),
                           "mad": None if pd.isna(mad) else float(mad), "threshold": float(threshold),
                           "zero_or_missing_mad": degenerate}
    return {"status": "committed", "summary": "Added MAD outlier flags; source measurements unchanged.",
            "changed_records": total, "archived_records": 0, "dataset": output, "details": {"columns": details}}


def validate_allowed_categories(
    frame: pd.DataFrame, *, allowed_values: Mapping[str, Sequence[str]], **kwargs: Any,
) -> dict[str, Any]:
    """Flag values outside explicit vocabularies; never rewrite categories."""
    if not isinstance(allowed_values, Mapping) or not allowed_values:
        raise ValueError("allowed_values must be a non-empty mapping.")
    _require_columns(frame, list(allowed_values))
    details = {}
    for column, allowed in allowed_values.items():
        if not isinstance(allowed, (list, tuple, set)) or not allowed:
            raise ValueError(f"Allowed values for {column} must be non-empty.")
        unexpected = frame.loc[frame[column].notna() & ~frame[column].isin(allowed), column]
        details[column] = {"unexpected_count": int(len(unexpected)),
                           "unexpected_values": sorted(map(str, unexpected.unique()))[:100],
                           "allowed_value_count": len(allowed)}
    return _report("Categorical conformance checked; original categories retained.",
                   {"columns": details})


def validate_temporal_order(
    frame: pd.DataFrame, *, start_column: str, end_column: str,
    require_both: bool = False, **kwargs: Any,
) -> dict[str, Any]:
    """Check explicit event ordering after caller supplies parsed datetime columns."""
    _require_columns(frame, [start_column, end_column])
    for column in (start_column, end_column):
        if not pd.api.types.is_datetime64_any_dtype(frame[column]):
            raise ValueError(f"{column} must already be parsed as datetime; inference is not performed.")
    missing = frame[start_column].isna() | frame[end_column].isna()
    invalid = frame[start_column].notna() & frame[end_column].notna() & (frame[start_column] > frame[end_column])
    return _report("Temporal ordering checked; timestamps were not modified.",
                   {"start_column": start_column, "end_column": end_column,
                    "missing_endpoint_rows": int(missing.sum()), "reversed_interval_rows": int(invalid.sum()),
                    "valid": not bool(invalid.any()) and (not require_both or not bool(missing.any()))})


def compare_cross_table_patient_values(
    tables: Mapping[str, pd.DataFrame], *, patient_key: str,
    columns_by_table: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Report conflicting patient-level attributes across tables without choosing a winner."""
    if not tables or not columns_by_table:
        raise ValueError("tables and columns_by_table must be non-empty.")
    for table_name, columns in columns_by_table.items():
        if table_name not in tables:
            raise ValueError(f"Unknown table: {table_name}")
        _require_columns(tables[table_name], [patient_key, *columns])
    conflicts: dict[str, Any] = {}
    for column in sorted({c for cols in columns_by_table.values() for c in cols}):
        observed: dict[str, set[str]] = {}
        for table_name, columns in columns_by_table.items():
            if column not in columns:
                continue
            subset = tables[table_name][[patient_key, column]].dropna(subset=[patient_key, column])
            for patient, value in subset.itertuples(index=False, name=None):
                observed.setdefault(str(patient), set()).add(str(value))
        inconsistent = {patient: sorted(values) for patient, values in observed.items() if len(values) > 1}
        conflicts[column] = {"patients_with_conflicts": len(inconsistent),
                             "examples": dict(list(inconsistent.items())[:50])}
    return {"status": "completed", "details": {"patient_attribute_conflicts": conflicts,
            "interpretation": "Conflicts are reported, not reconciled; table grain and effective dates must be considered."}}


def validate_table_grain(
    frame: pd.DataFrame, *, key_columns: Sequence[str], expected_grain: str,
) -> dict[str, Any]:
    """Check declared row grain using key uniqueness; does not infer the clinical grain."""
    if not isinstance(expected_grain, str) or not expected_grain.strip():
        raise ValueError("expected_grain must be explicitly documented.")
    result = validate_primary_key(frame, columns=key_columns, allow_null=False)
    return {"status": "completed", "details": {"expected_grain": expected_grain,
            "key_validation": result["details"],
            "grain_contract_satisfied": result["details"]["valid"],
            "warning": "The caller must define a clinically correct grain; uniqueness alone cannot prove it."}}


def subgroup_missingness_association(
    frame: pd.DataFrame, *, outcome_column: str, subgroup_column: str, **kwargs: Any,
) -> dict[str, Any]:
    """Test association between missingness and a declared subgroup using chi-square.

    This is exploratory only; it cannot identify the missingness mechanism.
    """
    _require_columns(frame, [outcome_column, subgroup_column])
    missing = frame[outcome_column].isna()
    subgroup = frame[subgroup_column].astype("string").fillna("<NULL>")
    table = pd.crosstab(subgroup, missing)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return _report("Insufficient variation for subgroup missingness association test.",
                       {"test": "chi_square", "p_value": None, "valid_test": False,
                        "interpretation_limit": "Insufficient variation for an association test; no missingness mechanism is inferred."})
    if table.shape == (2, 2):
        from scipy.stats import fisher_exact
        odds_ratio, p_value = fisher_exact(table.to_numpy())
        return _report("Exploratory Fisher exact test completed; this does not establish MCAR/MAR/MNAR.",
                       {"test": "fisher_exact", "odds_ratio": float(odds_ratio), "p_value": float(p_value),
                        "contingency_table": table.to_dict(),
                        "interpretation_limit": "Association is not a missingness-mechanism diagnosis."})
    statistic, p_value, dof, expected = chi2_contingency(table)
    if float(expected.min()) < 5:
        return _report("Descriptive subgroup comparison only; expected counts are too small for the asymptotic chi-square approximation.",
                       {"test": None, "p_value": None, "minimum_expected_count": float(expected.min()),
                        "contingency_table": table.to_dict(),
                        "interpretation_limit": "No inferential conclusion; association is not a missingness-mechanism diagnosis."})
    return _report("Exploratory chi-square test completed; this does not establish MCAR/MAR/MNAR.",
                   {"test": "chi_square", "statistic": float(statistic), "p_value": float(p_value),
                    "degrees_of_freedom": int(dof), "minimum_expected_count": float(expected.min()),
                    "contingency_table": table.to_dict(),
                    "interpretation_limit": "Association is not a missingness-mechanism diagnosis."})
