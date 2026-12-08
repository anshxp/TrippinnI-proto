# LLM-guided dataset analysis

This package is integrated into the main orchestrator and runs after the existing
profiling and cross-table context stages when explicitly enabled.

## Workflow

1. Discover all source files through the loader catalog.
2. Read the first **20,000 data rows** of each file in source order (or all rows
   when a file is shorter) to inspect its schema.
3. Write `outputs/llm_guided/global_schema_map.json`. This file contains only
   `file_name` and `columns` for each discovered file. It contains no dtypes,
   statistics, examples, row counts, or inferred relationships.
4. For each file, read its first 20,000 rows again and write a separate compact
   aggregate profiling report to
   `outputs/llm_guided/profiling/<table>_profile_20k.json`. No source rows or
   raw examples are included.
5. Run four separate LLM prompt calls for that file:
   - `schema`: physical dtype assessment and semantic column classification.
   - `quality`: evidence-based data-quality issue assessment.
   - `methods`: candidate rule-based, ML, and DL preprocessing methods.
   - `execution`: protected columns, execution constraints, and validation plan.
6. Write the structured result to
   `outputs/llm_guided/guidance/<table>_llm_guidance.json`.

The complete global schema map is included in every one of the four prompts.
Key/relationship evidence from the existing profiler is passed separately; the
schema map itself remains strictly file names plus column names. Shared column
names alone are not treated as proof of a foreign-key relationship.

## Provider routing

Gemini (`gemini-3.5-flash-lite` by default) and Groq (`openai/gpt-oss-120b` by default) are both supported hosted providers. Configure both keys to enable failover. Table selection uses `TRIPPINNI_LLM_GUIDED_PROVIDER`; preprocessing planning independently uses `TRIPPINNI_PREPROCESSING_PROVIDER`. Each accepts `gemini`, `groq`, or `auto`. The preferred provider is attempted first and the other is used if the request fails or returns unusable JSON. Both providers can serve every task.

PowerShell example (from the repository root):

```powershell
$env:GEMINI_API_KEY = "your-gemini-key"
$env:GROQ_API_KEY = "your-groq-key"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
$env:GROQ_MODEL = "openai/gpt-oss-120b"
$env:TRIPPINNI_LLM_GUIDED_ENABLED = "1"

# Test each configured provider independently before profiling.
python -m llm_guided.providers

# Then run the dataset pipeline with its required CLI arguments.
python app.py --dataset-type mimic-iv --dataset-path "C:\\path\\to\\mimiciv\\3.1"
```

The connectivity test sends only a small JSON ping and prints a provider-specific
success or error. It does not upload dataset metadata. API keys are read from the
repository-root `.env` file as well as the process environment.

Do not commit API keys. Set them as environment variables or use a local,
git-ignored secrets file. Model IDs can be changed through `GEMINI_MODEL` and
`GROQ_MODEL` if a model is unavailable to the account.

## Important boundaries

- LLM-guided analysis is disabled by default. It must be explicitly enabled
  because it makes external API calls and may incur quota usage.
- The main profiler and quality detectors operate on the same deterministic
  first 20,000 source rows (or all rows when a file is shorter). The LLM-specific
  aggregate profile is a separate report over that same prefix.
- The global schema inventory reads CSV headers only; it does not scan 20,000
  rows merely to discover column names.
- Only aggregate profiling metadata is sent to the LLM. Source rows are never
  included in prompts.
- Aggregate metadata and column names can still be sensitive. Do not send PHI,
  direct identifiers, clinical notes, or patient-level data to free-tier hosted
  providers. Review applicable data-use terms and de-identify metadata.
- The LLM recommends and classifies; it does not execute transformations,
  delete columns, impute values, or select a final algorithm winner.
- IDs and timestamps are protected from reconstruction or default imputation.
- A provider failure or invalid JSON is recorded for that file; analysis then
  continues with the remaining files. Existing profiling and quality reports
  remain available.
