# Duplicate analysis in profiling reports

The profiling engine includes duplicate analysis inside the generated profile report.
No separate diagnosis script is required for this workflow.

## Report field

`dataset.duplicate_analysis` contains:

- `exact_duplicate_rows`: exact duplicate-row count using the profiler's keep-first/excess count.
- `exact_duplicate_percentage`: percentage of rows counted as excess exact duplicates.
- `fuzzy_value_matching`: fuzzy text-value matching results.

## Fuzzy matching

Fuzzy matching uses RapidFuzz ratio over normalized unique values in eligible
text-like columns. It lowercases/case-folds values, trims whitespace, collapses
whitespace, ignores values shorter than the configured minimum length, and excludes
identifier columns (semantic identifier types and common ID-column names).

Configuration is controlled by the existing settings in `config.py`:

- `FUZZY_DUPLICATE_ENABLED`
- `FUZZY_DUPLICATE_THRESHOLD`
- `FUZZY_DUPLICATE_MIN_LENGTH`
- `FUZZY_DUPLICATE_MAX_VALUES_PER_COLUMN`
- `FUZZY_DUPLICATE_MAX_MATCHES_PER_VALUE`

Each reported pair includes normalized values, similarity score, and each value's
frequency in the profiling scope. The report also records whether the scope is the
full dataframe or a bounded sample, and how many rows were included.

## Important interpretation

Fuzzy matches are **candidate similar values**, not confirmed duplicate records.
Two rows with a similar value in one column can differ in other fields and may be
legitimate separate records. The report does not recommend or execute deletion.

For full-frame profiling, exact duplicate counts use the complete dataframe. Fuzzy
matching is bounded by `MAX_ROWS_FOR_DETECTION` for large datasets.

For chunked profiling, exact duplicate counts are disk-backed and accumulated
across chunks; fuzzy matching runs on a deterministic bounded row sample. When the
sample contains all rows, its scope is reported as `full_dataframe`; otherwise
it is reported as `bounded_sample`.

The profiler report is the diagnosis source for this workflow. Any subsequent
decision or operation should be based on its generated report and documented audit.
