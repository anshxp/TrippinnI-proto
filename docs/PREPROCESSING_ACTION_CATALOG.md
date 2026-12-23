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
| `profile_missingness_patterns` | Co-missingness, common missingness masks and subgroup rates | Diagnostic only; never labels MCAR/MAR/MNAR |
| `validate_schema` | Required-column and declared logical-dtype checks | Diagnostic only; never coerces types |
| `validate_primary_key` | Nullability and uniqueness of declared composite keys | Diagnostic only; never deduplicates |
| `validate_numeric_bounds` | Checks caller-supplied, clinically validated numeric bounds | Diagnostic only; never clips or removes values |
| `flag_mad_outliers` | Robust modified-z-score flags using median absolute deviation | Adds flags; never removes observations |
| `validate_allowed_categories` | Checks values against an explicit vocabulary | Diagnostic only; unexpected values retained |
| `validate_temporal_order` | Checks ordering between explicitly parsed datetime columns | Diagnostic only; never infers or changes timestamps |
| `subgroup_missingness_association` | Exploratory association between field missingness and a subgroup | Diagnostic only; never diagnoses the missingness mechanism |

## Additional clinical-quality validators

The `preprocessing.clinical_quality` module also exposes reusable multi-table helpers:
`validate_foreign_key` checks declared single/composite references against a parent table;
`compare_cross_table_patient_values` reports conflicting patient attributes without selecting
a winning value; and `validate_table_grain` checks a caller-declared row-grain key. These
helpers are deliberately not exposed to the single-table LLM planner yet: the current chunk
executor does not receive a validated multi-table context. They must be called by the data
orchestration layer after the relevant tables and key contracts have been explicitly loaded.

The subgroup missingness association helper uses Fisher's exact test for 2x2 tables and only
uses the asymptotic chi-square test when expected counts support it. It reports descriptive
results without a p-value when expected counts are too small. Statistical association is not
evidence that data are MCAR, MAR or MNAR.

Numeric plausibility bounds and category vocabularies must be supplied from versioned,
source-appropriate metadata. The system must not invent universal clinical ranges or
vocabularies. A valid schema/type check is not a clinical validation.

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
