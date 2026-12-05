# LLM-guided preprocessing

The package introduces a file-scoped LLM analysis layer.

## Sampling
Inspect the deterministic first **20,000 data rows** in source order for every file,
or all rows when a file contains fewer. This is not random sampling and not a percentage.
CSV and CSV.GZ prefix reads are supported.

## Artifacts
- One compact dataset-wide schema map for every discovered file and its columns.
- Existing detailed profiling reports remain separate, one per file.
- One LLM guidance JSON per analyzed file.

Relationships must be supported by profiling key evidence; matching column names alone
do not prove a foreign key.

## Four prompt stages
1. Schema and semantic column classification.
2. Evidence-based data-quality assessment.
3. Candidate preprocessing method recommendations.
4. Execution constraints and validation plan.

The LLM does not transform data, execute algorithms, or select a final winner.
Deterministic execution and evaluation remain separate.

## Providers
Set GEMINI_API_KEY and/or GROQ_API_KEY. Gemini is primary when configured; Groq is fallback.
Optional model overrides: GEMINI_MODEL and GROQ_MODEL. Defaults can be overridden to match
models enabled for the account.

## Privacy
Do not send patient-level records, direct identifiers, free-text clinical notes or PHI to
hosted free-tier APIs. Profiling summaries and examples can still be sensitive; de-identify
and review before external transmission.

## Integration status
This initial package is isolated. The application must call build_dataset_schema_map after
file discovery and invoke analyze_file separately for each file's profiling report.
It does not yet wire into the main orchestrator or execute/evaluate candidates.
