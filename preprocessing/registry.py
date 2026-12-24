""""Allow-listed, conservative dataframe actions for the prototype."""
from __future__ import annotations
import json, uuid, hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.ensemble import IsolationForest
from preprocessing.agent import ActionSpec


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    columns = {}
    for name in df.columns:
        s = df[name]
        item = {"dtype": str(s.dtype), "rows": len(s), "missing_count": int(s.isna().sum()), "missing_fraction": float(s.isna().mean()) if len(s) else 0.0, "distinct_non_null": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any():
            item["numeric_summary"] = {"min": float(s.min()), "q1": float(s.quantile(.25)), "median": float(s.median()), "q3": float(s.quantile(.75)), "max": float(s.max())}
        columns[str(name)] = item
    return {"row_count": len(df), "column_count": len(df.columns), "columns": columns, "duplicate_row_candidates": int(df.duplicated().sum())}


def _column(df, params):
    c = params.get("column")
    if not isinstance(c, str) or c not in df.columns: raise ValueError("parameters.column must be an existing column")
    return c


def _result(df, summary, changed=0, archived=0, details=None):
    return {"status":"committed", "summary":summary, "changed_records":int(changed), "archived_records":int(archived), "dataset":df, "details":details or {}}


def missingness(df, **kwargs):
    return _result(df.copy(deep=True), "Missingness profiled; no values changed.", details=profile_dataframe(df)["columns"])


def duplicates(df, **kwargs):
    count = int(df.duplicated(keep=False).sum())
    return _result(df.copy(deep=True), f"Flag-only exact duplicate scan: {count} rows in duplicate groups; no rows removed.", count, details={"rows_in_duplicate_groups":count})


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        str(column) for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ]


def validate_action_parameters(df: pd.DataFrame, action_name: str, parameters: dict[str, Any], *, allow_small_sample: bool = False) -> dict[str, Any]:
    """Validate and normalize planner parameters before a handler can execute."""
    if not isinstance(parameters, dict):
        raise ValueError("Action parameters must be a JSON object.")
    allowed = {
        "report_missingness": set(),
        "report_exact_duplicates": set(),
        "flag_iqr_outliers": {"column", "columns"},
        "isolation_forest_flags": {"columns", "contamination"},
        "median_imputation": {"column"},
        "add_missingness_indicators": {"columns"},
        "normalize_whitespace": {"columns"},
        "standardize_categories": {"column", "mapping", "output_column"},
        "parse_datetime_column": {"column", "format", "output_column"},
        "coerce_numeric_column": {"column", "output_column"},
        "convert_units": {"column", "factor", "offset", "source_unit", "target_unit", "output_column"},
        "profile_missingness_patterns": {"columns", "subgroup_columns"},
        "validate_schema": {"required_columns", "expected_dtypes"},
        "validate_primary_key": {"columns", "allow_null"},
        "validate_numeric_bounds": {"bounds"},
        "flag_mad_outliers": {"columns", "threshold"},
        "validate_allowed_categories": {"allowed_values"},
        "validate_temporal_order": {"start_column", "end_column", "require_both"},
        "subgroup_missingness_association": {"outcome_column", "subgroup_column"},
    }
    if action_name not in allowed:
        raise ValueError(f"Unknown action: {action_name!r}")
    unknown = set(parameters) - allowed[action_name]
    if unknown:
        raise ValueError(f"Unexpected parameter(s) for {action_name}: {sorted(unknown)}")

    normalized = dict(parameters)
    if action_name in {"report_missingness", "report_exact_duplicates"}:
        if normalized:
            raise ValueError(f"{action_name} does not accept parameters.")
        return {}

    if action_name == "flag_iqr_outliers":
        if "column" in normalized and "columns" in normalized:
            raise ValueError("Provide either column or columns, not both.")
        columns = normalized.get("columns")
        if columns is None:
            columns = [normalized.get("column")]
        if not isinstance(columns, list) or not columns or any(not isinstance(c, str) for c in columns):
            raise ValueError("flag_iqr_outliers requires column or a non-empty columns list.")
        if len(columns) != len(set(columns)):
            raise ValueError("flag_iqr_outliers columns must be unique.")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Unknown column(s) for flag_iqr_outliers: {missing}. Available columns: {list(df.columns)}")
        invalid = [c for c in columns if c not in _numeric_columns(df)]
        if invalid:
            raise ValueError(f"IQR flags require non-boolean numeric columns; invalid: {invalid}")
        return {"columns": sorted(columns)}

    if action_name == "isolation_forest_flags":
        columns = normalized.get("columns")
        if not isinstance(columns, list) or not columns or any(not isinstance(c, str) for c in columns):
            raise ValueError("isolation_forest_flags requires a non-empty columns list.")
        if len(columns) != len(set(columns)):
            raise ValueError("isolation_forest_flags columns must be unique.")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Unknown column(s) for isolation_forest_flags: {missing}. Available columns: {list(df.columns)}")
        invalid = [c for c in columns if c not in _numeric_columns(df)]
        if invalid:
            raise ValueError(f"Isolation Forest requires non-boolean numeric columns; invalid: {invalid}")
        contamination = float(normalized.get("contamination", 0.02))
        if not 0.001 <= contamination <= 0.1:
            raise ValueError("contamination must be between 0.001 and 0.1")
        numeric_frame = df[columns].apply(pd.to_numeric, errors="coerce")
        complete_rows = int(numeric_frame.notna().all(axis=1).sum())
        if complete_rows < 20 and not allow_small_sample:
            raise ValueError(f"Isolation Forest requires at least 20 complete rows; found {complete_rows}.")
        return {"columns": sorted(columns), "contamination": contamination}

    if action_name == "median_imputation":
        column = _column(df, normalized)
        if column not in _numeric_columns(df):
            raise ValueError("Median imputation requires a non-boolean numeric column.")
        return {"column": column}

    if action_name in {"add_missingness_indicators", "normalize_whitespace"}:
        columns = normalized.get("columns")
        if not isinstance(columns, list) or not columns or any(not isinstance(c, str) for c in columns):
            raise ValueError(f"{action_name} requires a non-empty columns list.")
        if len(columns) != len(set(columns)):
            raise ValueError(f"{action_name} columns must be unique.")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Unknown column(s): {missing}")
        from preprocessing.transformations import _is_protected_column
        protected = [c for c in columns if _is_protected_column(c)]
        if protected:
            raise ValueError(f"Protected identifier/time columns cannot be transformed: {protected}")
        if action_name == "normalize_whitespace":
            invalid = [c for c in columns if not (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))]
            if invalid:
                raise ValueError(f"Whitespace normalization requires text columns: {invalid}")
        return {"columns": list(columns)}

    if action_name in {"standardize_categories", "parse_datetime_column", "coerce_numeric_column", "convert_units"}:
        column = _column(df, normalized)
        from preprocessing.transformations import _is_protected_column, _is_identifier_column, _is_temporal_column
        if _is_identifier_column(column):
            raise ValueError(f"Identifier/key columns cannot be transformed: {column}")
        if action_name == "parse_datetime_column" and not _is_temporal_column(column):
            raise ValueError(f"Datetime parsing is restricted to explicitly named temporal columns: {column}")
        if action_name != "parse_datetime_column" and _is_protected_column(column):
            raise ValueError(f"Protected identifier/time column cannot be transformed: {column}")
        output_column = normalized.get("output_column")
        if output_column is not None and (not isinstance(output_column, str) or not output_column.strip()):
            raise ValueError("output_column must be a non-empty string.")
        if output_column is not None and output_column in df.columns:
            raise ValueError(f"Derived output column already exists: {output_column}")
        if output_column is not None:
            from preprocessing.transformations import _is_identifier_column
            if _is_identifier_column(output_column):
                raise ValueError(f"Derived output cannot use a protected identifier/key name: {output_column}")
        if action_name == "standardize_categories":
            mapping = normalized.get("mapping")
            if not isinstance(mapping, dict) or not mapping or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
                raise ValueError("standardize_categories requires a non-empty string-to-string mapping.")
            if not (pd.api.types.is_object_dtype(df[column]) or pd.api.types.is_string_dtype(df[column])):
                raise ValueError("standardize_categories requires a text/category column.")
        elif action_name == "parse_datetime_column":
            if not isinstance(normalized.get("format"), str) or not normalized["format"]:
                raise ValueError("parse_datetime_column requires an explicit datetime format.")
        elif action_name == "coerce_numeric_column":
            if column in _numeric_columns(df):
                raise ValueError("coerce_numeric_column is only for non-numeric source columns.")
        elif action_name == "convert_units":
            if column not in _numeric_columns(df):
                raise ValueError("convert_units requires a non-boolean numeric column.")
            import math
            factor = normalized.get("factor")
            offset = normalized.get("offset", 0)
            if not isinstance(factor, (int, float)) or isinstance(factor, bool) or factor == 0 or not math.isfinite(float(factor)):
                raise ValueError("convert_units requires a finite, non-zero numeric factor.")
            if not isinstance(offset, (int, float)) or isinstance(offset, bool) or not math.isfinite(float(offset)):
                raise ValueError("convert_units offset must be finite and numeric.")
            if not all(isinstance(normalized.get(key), str) and normalized[key] for key in ("source_unit", "target_unit")):
                raise ValueError("convert_units requires explicit source_unit and target_unit.")
        return normalized
    clinical_actions = {
        "profile_missingness_patterns", "validate_schema", "validate_primary_key",
        "validate_numeric_bounds", "flag_mad_outliers", "validate_allowed_categories",
        "validate_temporal_order", "subgroup_missingness_association",
    }
    if action_name in clinical_actions:
        if action_name == "profile_missingness_patterns":
            columns = normalized.get("columns", list(df.columns))
            groups = normalized.get("subgroup_columns", [])
            if not isinstance(columns, list) or not columns or len(columns) != len(set(columns)):
                raise ValueError("columns must be a non-empty unique list.")
            if not isinstance(groups, list) or len(groups) != len(set(groups)):
                raise ValueError("subgroup_columns must be a unique list.")
            missing = [c for c in [*columns, *groups] if c not in df.columns]
            if missing: raise ValueError(f"Unknown columns: {missing}")
        elif action_name == "validate_schema":
            if not isinstance(normalized.get("required_columns"), list) or not isinstance(normalized.get("expected_dtypes", {}), dict):
                raise ValueError("required_columns must be a list and expected_dtypes an object.")
        elif action_name == "validate_primary_key":
            cols = normalized.get("columns")
            if not isinstance(cols, list) or not cols or len(cols) != len(set(cols)) or any(c not in df.columns for c in cols):
                raise ValueError("columns must be a non-empty unique list of existing key columns.")
            if "allow_null" in normalized and not isinstance(normalized["allow_null"], bool):
                raise ValueError("allow_null must be boolean.")
        elif action_name == "validate_numeric_bounds":
            bounds = normalized.get("bounds")
            if not isinstance(bounds, dict) or not bounds or any(c not in df.columns for c in bounds):
                raise ValueError("bounds must map existing columns to explicit limits.")
        elif action_name == "flag_mad_outliers":
            cols, threshold = normalized.get("columns"), normalized.get("threshold", 3.5)
            import math
            if not isinstance(cols, list) or not cols or len(cols) != len(set(cols)) or any(c not in _numeric_columns(df) for c in cols):
                raise ValueError("columns must be unique existing numeric columns.")
            if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(float(threshold)) or threshold <= 0:
                raise ValueError("threshold must be positive and finite.")
        elif action_name == "validate_allowed_categories":
            values = normalized.get("allowed_values")
            if not isinstance(values, dict) or not values or any(c not in df.columns for c in values):
                raise ValueError("allowed_values must map existing columns to explicit value lists.")
        elif action_name == "validate_temporal_order":
            for key in ("start_column", "end_column"):
                col = normalized.get(key)
                if not isinstance(col, str) or col not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[col]):
                    raise ValueError(f"{key} must name an existing parsed datetime column.")
        elif action_name == "subgroup_missingness_association":
            if any(not isinstance(normalized.get(k), str) or normalized[k] not in df.columns for k in ("outcome_column", "subgroup_column")):
                raise ValueError("outcome_column and subgroup_column must name existing columns.")
        return normalized
    return normalized


def iqr_flags(df, *, parameters, **kwargs):
    normalized = validate_action_parameters(df, "flag_iqr_outliers", parameters)
    out = df.copy(deep=True)
    summaries = {}
    total_flagged = 0
    for column in normalized["columns"]:
        series = out[column]
        calibration = (kwargs.get("calibration") or {}).get(column)
        if calibration is not None:
            lower = calibration.get("lower")
            upper = calibration.get("upper")
        else:
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            spread = q3 - q1
            lower = q1 - 1.5 * spread if pd.notna(spread) and spread != 0 else None
            upper = q3 + 1.5 * spread if pd.notna(spread) and spread != 0 else None
        flags = (
            ((series < lower) | (series > upper)).fillna(False)
            if lower is not None and upper is not None
            else pd.Series(False, index=df.index)
        )
        flag_column = f"{column}__iqr_outlier_flag"
        out[flag_column] = flags.astype(bool)
        count = int(flags.sum())
        total_flagged += count
        summaries[column] = {"flag_column": flag_column, "flagged_rows": count}
    return _result(
        out,
        f"Added IQR outlier flags for {len(summaries)} column(s); no clinical values changed.",
        total_flagged,
        details={"columns": summaries},
    )


def isolation_forest(df, *, parameters, **kwargs):
    normalized = validate_action_parameters(
        df, "isolation_forest_flags", parameters,
        allow_small_sample=kwargs.get("calibration_model") is not None,
    )
    cols = normalized["columns"]
    frame = df[cols].apply(pd.to_numeric, errors="coerce")
    valid = frame.notna().all(axis=1)
    if int(valid.sum()) < 20 and kwargs.get("calibration_model") is None:
        raise ValueError("Isolation Forest requires at least 20 complete rows when fitting a new model")
    model = kwargs.get("calibration_model")
    if model is None:
        model = IsolationForest(
            n_estimators=100,
            contamination=normalized["contamination"],
            random_state=42,
            n_jobs=1,
        )
        model.fit(frame.loc[valid])
    flags = pd.Series(False, index=df.index)
    flags.loc[valid] = model.predict(frame.loc[valid]) == -1
    out = df.copy(deep=True)
    signature = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    suffix = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]
    flag_column = f"__isolation_forest_anomaly_flag_{suffix}"
    out[flag_column] = flags.astype(bool)
    return _result(
        out,
        f"Added {flag_column}; no records or clinical values removed.",
        int(flags.sum()),
        details={"columns": cols, "flag_column": flag_column, "flagged_rows": int(flags.sum())},
    )


def median_imputation(df, *, parameters, archive_dir, run_id, action_id, **kwargs):
    c=_column(df,parameters)
    if not pd.api.types.is_numeric_dtype(df[c]): raise ValueError("Median imputation only accepts numeric columns")
    missing=df[c].isna(); count=int(missing.sum())
    if count == 0: return _result(df.copy(deep=True),"No missing values; no change.")
    if df[c].notna().sum()==0: raise ValueError("Cannot impute an all-missing column")
    calibration = kwargs.get("calibration") or {}
    value = float(calibration["fill_value"]) if "fill_value" in calibration else float(df[c].median())
    root=Path(archive_dir)/"removed_or_replaced"; root.mkdir(parents=True,exist_ok=True)
    path=root/f"{run_id}_changes.jsonl"
    with path.open("a",encoding="utf-8") as f:
        for pos in range(len(df)):
            if bool(missing.iloc[pos]):
                f.write(json.dumps({"run_id":run_id,"action_id":action_id,"timestamp_utc":datetime.now(timezone.utc).isoformat(),"row_position":pos,"index_label":str(df.index[pos]),"column":c,"original_value":None,"reason":"median imputation","fill_value":value})+"\\n")
    out=df.copy(deep=True); out.loc[missing,c]=value
    return _result(out,f"Median-imputed {count} cells in {c}; original missing cells archived.",count,count,{"column":c,"fill_value":value})


def build_action_registry():
    specs=[
      ActionSpec("report_missingness","rule","Summarize missingness; no mutation.",parameter_schema={"type":"object","properties":{},"additionalProperties":False}),
      ActionSpec("report_exact_duplicates","rule","Report exact duplicate groups; never delete rows.",parameter_schema={"type":"object","properties":{},"additionalProperties":False}),
      ActionSpec("flag_iqr_outliers","rule","Add IQR outlier flags to one or more numeric columns.",parameter_schema={"type":"object","properties":{"column":{"type":"string","description":"One existing numeric column"},"columns":{"type":"array","items":{"type":"string"},"description":"One or more existing numeric columns"}},"oneOf":[{"required":["column"]},{"required":["columns"]}],"additionalProperties":False}),
      ActionSpec("isolation_forest_flags","ml","Add Isolation Forest anomaly flags for numeric columns.",parameter_schema={"type":"object","required":["columns"],"properties":{"columns":{"type":"array","items":{"type":"string"},"minItems":1},"contamination":{"type":"number","minimum":0.001,"maximum":0.1}},"additionalProperties":False}),
      ActionSpec("median_imputation","ml","Median-impute a numeric column after approval; archive original missing cells.",risk="review",requires_approval=True,parameter_schema={"type":"object","required":["column"],"properties":{"column":{"type":"string"}},"additionalProperties":False}),
    ]
    from preprocessing.transformations import build_transformation_actions
    transformation_specs, transformation_handlers = build_transformation_actions()
    specs.extend(transformation_specs)
    handlers = {"report_missingness":missingness,"report_exact_duplicates":duplicates,"flag_iqr_outliers":iqr_flags,"isolation_forest_flags":isolation_forest,"median_imputation":median_imputation}
    handlers.update(transformation_handlers)
    from preprocessing import clinical_quality as cq

    def quality_handler(name):
        def run(df, *, parameters, **kwargs):
            result = getattr(cq, name)(df, **parameters)
            # Preserve derived datasets returned by transformation handlers (e.g. MAD flags).
            # Pure validators do not return a dataset, so keep the input unchanged.
            if "dataset" not in result:
                result["dataset"] = df.copy(deep=True)
            return result
        return run

    quality_specs = [
        ActionSpec("profile_missingness_patterns", "rule", "Profile co-missingness and subgroup missingness rates; do not infer MCAR/MAR/MNAR.", parameter_schema={"type":"object","properties":{"columns":{"type":"array","items":{"type":"string"}},"subgroup_columns":{"type":"array","items":{"type":"string"}}},"additionalProperties":False}),
        ActionSpec("validate_schema", "rule", "Validate required columns and declared logical dtypes without coercion.", parameter_schema={"type":"object","required":["required_columns"],"properties":{"required_columns":{"type":"array","items":{"type":"string"}},"expected_dtypes":{"type":"object","additionalProperties":{"enum":["numeric","integer","string","datetime","boolean"]}}},"additionalProperties":False}),
        ActionSpec("validate_primary_key", "rule", "Check declared primary/composite-key nullability and uniqueness; never deduplicate.", parameter_schema={"type":"object","required":["columns"],"properties":{"columns":{"type":"array","items":{"type":"string"},"minItems":1},"allow_null":{"type":"boolean"}},"additionalProperties":False}),
        ActionSpec("validate_numeric_bounds", "rule", "Check caller-supplied, clinically validated numeric bounds; flag only.", parameter_schema={"type":"object","required":["bounds"],"properties":{"bounds":{"type":"object"}},"additionalProperties":False}),
        ActionSpec("flag_mad_outliers", "rule", "Add robust median-absolute-deviation outlier flags; never remove observations.", parameter_schema={"type":"object","required":["columns"],"properties":{"columns":{"type":"array","items":{"type":"string"},"minItems":1},"threshold":{"type":"number","exclusiveMinimum":0}},"additionalProperties":False}),
        ActionSpec("validate_allowed_categories", "rule", "Check explicit categorical vocabularies; preserve unexpected values.", parameter_schema={"type":"object","required":["allowed_values"],"properties":{"allowed_values":{"type":"object"}},"additionalProperties":False}),
        ActionSpec("validate_temporal_order", "rule", "Check ordering between explicitly parsed datetime columns; do not infer timestamps.", parameter_schema={"type":"object","required":["start_column","end_column"],"properties":{"start_column":{"type":"string"},"end_column":{"type":"string"},"require_both":{"type":"boolean"}},"additionalProperties":False}),
        ActionSpec("subgroup_missingness_association", "rule", "Exploratory chi-square association of missingness with an observed subgroup; not an MCAR/MAR/MNAR classifier.", parameter_schema={"type":"object","required":["outcome_column","subgroup_column"],"properties":{"outcome_column":{"type":"string"},"subgroup_column":{"type":"string"}},"additionalProperties":False}),
    ]
    specs.extend(quality_specs)
    for spec in quality_specs:
        handlers[spec.name] = quality_handler(spec.name)
    return specs, handlers
