# Preprocessing integrity evaluation base

`quality.preprocessing_integrity.PreprocessingIntegrityEvaluator` provides deterministic before/after checks for a single table. It emits the existing `DetectorResult` / `Issue` models and is observational only.

## Checks in this base

- Row-count changes and removed source columns.
- Identifier value changes and identifier dtype drift.
- Leading-zero loss in code-like columns (e.g. `icd_code`).
- Net increases in missing values by column.
- Reversed ordering for recognized timestamp pairs (admission/discharge, ICU in/out, and generic start/end pairs).
- Zero-yield Boolean outlier/anomaly flags, reported as low-severity review signals.

## Important boundaries

- It does not repair data or decide clinical validity.
- Code columns should be loaded as strings before preprocessing; once leading zeros are lost during ingestion, this evaluator cannot reconstruct them.
- Row-level checks assume source and processed rows remain in the same order. If row order or identity changes, callers must align records by a verified key before comparison.
- Temporal pairs are structural checks, not clinical plausibility rules. Exceptions and domain-specific semantics require explicit rule configuration.
- A zero-yield anomaly flag is a diagnostic signal, not proof that the detector is incorrect.
- Results are sample-scoped when called on the configured 20,000-row prefix.

This module is not yet wired into the LangGraph runner. Integration should be a separate step after this base is tested.


## Detector agreement

When Boolean IQR and Isolation Forest flag columns are present, the evaluator also reports intersection, union, Jaccard agreement, and whether one flag set is a subset of the other. These are descriptive agreement statistics only. Agreement does not establish anomaly-detection accuracy without adjudicated labels or another defensible reference.


Column removal is severity-aware: identifier/code removal is critical, temporal-field removal is high, and ordinary feature removal is a low-severity plan-review signal. Row-count changes are high-severity review signals rather than automatic proof of corruption, because an explicitly planned deduplication can legitimately change row counts.
