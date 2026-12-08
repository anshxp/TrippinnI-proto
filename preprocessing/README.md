# Preprocessing agent

- `agent.py`: hosted Gemini/Groq planner over the registered-action allow-list.
- `registry.py`: allow-listed Rule and ML handlers.
- `runtime.py`: bounded DataFrame/chunk runner with iterative planning, deterministic execution, per-action logs, and per-file reports.
- `csv_runtime.py`: chunked CSV runner. It reuses one provider router for the complete table.
- `DECISION_RULES.md`: decision catalogue and clinical-data guardrails.

## Hosted provider configuration

Both preprocessing planning and sequential table selection use the hosted provider router in `llm_guided/providers.py`.

Set one or both API keys in the repository-root `.env` file:

```dotenv
GEMINI_API_KEY=your-gemini-api-key
GROQ_API_KEY=your-groq-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
GROQ_MODEL=openai/gpt-oss-120b
TRIPPINNI_LLM_GUIDED_PROVIDER=gemini
TRIPPINNI_PREPROCESSING_PROVIDER=groq
```

When both keys are configured, each stage can independently prefer `gemini`, `groq`, or `auto` using `TRIPPINNI_LLM_GUIDED_PROVIDER` and `TRIPPINNI_PREPROCESSING_PROVIDER`. The preferred provider is attempted first and the other provider is used as failover if it returns an error or unusable JSON. Defaults are Gemini-first for both stages. If only one key is configured, that provider is used directly. The router applies provider-specific pacing and retries rate-limit responses. No Ollama server or local model is required.

Check connectivity independently:

```powershell
python -m llm_guided.providers
```

This sends a small JSON ping to each configured provider. It does not upload dataset profiles.

## Execution boundary

The hosted planner receives compact profile metadata, the action allow-list, recent action history, and approved aggregate context metadata. It does not receive source rows. It returns one JSON action recommendation at a time. Python validates the action name and parameter object against the registry and executes only the corresponding deterministic handler. The DataFrame remains local.

The sequential dataset runner reuses the same configured provider router for table selection and chunk-level preprocessing planning. The standalone CSV runner creates one router per table run and shares it across that table's chunks. Audit reports record configured providers and the provider that most recently succeeded.

## Run a bounded CSV

```powershell
python -m preprocessing.csv_runtime path/to/input.csv --output-dir outputs/preprocessing --chunksize 1000 --max-rows 5000 --max-iterations 2
```

The source CSV is never modified. Each chunk receives a profile, planner decisions, action report, and archive; processed chunks are streamed into one output CSV. The writer aligns generated columns across chunks. The default row cap is explicit; unbounded preprocessing is disabled.

## Registered actions and safeguards

- Rule: missingness report, exact-duplicate report (flag-only), IQR outlier flags.
- ML: Isolation Forest anomaly flags.
- Median imputation is excluded by default. It can only be enabled explicitly with `--allow-imputation`; this is not a clinical approval workflow.
- Duplicate and anomaly methods currently flag records rather than deleting them.
- IDs and timestamps must remain protected from reconstruction or default imputation.
- If provider planning fails, the chunk is preserved unchanged and the failure is recorded. No local-model fallback is performed.
- An action must be registered and permitted before Python executes it. Model output is never executed as code.

## Chunk consistency and clinical validation

Each chunk is currently profiled and planned independently. Consequently, action choices and learned thresholds can differ between chunks. The current implementation does not provide dataset-global thresholds, rollback across all chunk archives, clinical approval, or a validated EHR remediation workflow.

Use synthetic or appropriately de-identified fixtures for initial testing. Do not send PHI, direct identifiers, clinical notes, or patient-level data to hosted providers. Aggregate metadata and column names can still be sensitive; review them and applicable data-use terms before enabling external calls. Do not commit API keys, clinical data, processed outputs, archives, or reports to Git.

Successful execution and row preservation do not establish clinical validity. Review action logs, schema changes, row counts, missingness, and subgroup effects before downstream use.
