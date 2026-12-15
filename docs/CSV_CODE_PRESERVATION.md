# Healthcare code-preserving CSV ingestion

preprocessing.csv_io detects code-like column names from the CSV header and loads those fields as pandas string dtype. This prevents numeric-looking code identifiers such as 00123 from being inferred as integers and losing significant leading zeros.

The rule applies to columns named code, ending in _code, and the known ICD aliases. It deliberately does not cast ordinary numeric measurements or version columns to strings.

Use the same dtype overrides for source profiling, preprocessing chunks, and output reassembly. Otherwise a later read can reintroduce the exact corruption the initial read avoided.
