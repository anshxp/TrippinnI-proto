# TrippinnI preprocessing action catalogue

This catalogue extends the existing preprocessing registry. LangGraph remains the orchestrator:
it profiles the current table, asks the existing hosted LLM planner for a bounded plan, validates
the plan against this registry, and executes Python handlers through
`preprocessing.plan_executor.execute_plan_on_dataframe` in bounded CSV chunks.

The LLM does not execute code, access patient rows, or invent transformations. The planner sees
aggregate profiles, approved action descriptions, and JSON parameter schemas only.

## Registered operations

| Action | Purpose | Mutation policy |
|---|---|---|
| `report_missingness` | Summarize column-level missingness | Diagnostic only |
| `report_exact_duplicates` | Identify exact duplicate groups | Flag/report only; never delete |
| `flag_iqr_outliers` | Add IQR outlier flags | Adds flags; never caps or removes values |
| `isolation_forest_flags` | Add multivariate anomaly flags | Adds flags; never removes values |
| `median_imputation` | Median-impute a numeric field | Disabled by default; approval required; archive original cells |
| `add_missingness_indicators` | Add binary missingness columns | Adds derived columns; source values unchanged |
| `normalize_whitespace` | Trim and collapse whitespace in text | Adds derived columns; source text unchanged |
| `standardize_categories` | Apply an explicit category mapping | Approval required; writes a derived column; unmapped values retained |
| `parse_datetime_column` | Parse a temporal field with an explicit format | Writes a derived datetime column; original timestamp retained |
| `coerce_numeric_column` | Parse a non-numeric field into a numeric derivative | Adds a parse-failure flag; original values retained |
| `convert_units` | Apply an explicit affine unit conversion | Approval required; writes a derived measurement column |

## EHR safety constraints

- Source CSVs are never modified in place.
- No operation silently deletes rows or removes duplicate records.
- Patient, encounter, stay, visit, and other identifier/key fields are protected.
- Timestamp fields are protected from generic transformations. The datetime parser is the
  narrow exception: it requires a temporal-looking source column and an explicit format, and
  writes a separate derived field.
- Category mappings and unit conversions require human approval because a technically valid
  mapping may still be clinically or operationally wrong.
- Imputation remains disabled unless explicitly enabled in configuration and approved.
- Missingness is not interpreted as clinical absence. The system reports/flags missingness but
  does not infer why a value is absent.
- Outlier detection flags observations; it does not assume that statistically unusual values
  are errors.
- Each plan is validated before execution. The deterministic executor revalidates each chunk.
- Existing LangGraph row-prefix and chunk-size controls remain authoritative. For the current
  MIMIC run, retain the five-table allowlist, 20,000-row prefix per table, and 1,000-row chunks.

## Deliberately deferred

Automatic row deletion, blanket imputation, numeric scaling, one-hot encoding, free-text
rewriting, inferred category mappings, and inferred unit conversions are not part of this raw
EHR preprocessing layer. They depend on downstream analytical objectives, clinical context,
or explicit domain approval. They can be added later as separate, opt-in downstream
feature-engineering stages rather than silently changing source semantics.

## LangGraph integration

No new graph node or provider integration is required for these operations. The existing
LangGraph runner imports `build_action_registry()`; the table planner derives its available
actions from the returned `ActionSpec` objects; the plan validator checks the same registry;
and the chunk executor dispatches through the corresponding handler map. This keeps the
model/provider layer separate from deterministic application-layer transformations.
