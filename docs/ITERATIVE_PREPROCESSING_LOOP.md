# Iterative LLM-guided preprocessing

## Per-table feedback loop

Each selected table is processed through a bounded LangGraph loop:

1. Profile the current working dataset (initially the source prefix).
2. Ask the planning LLM for the next incremental action set and a readiness decision.
3. Validate every proposed action against the allow-listed registry, schema, and safety rules.
4. Execute the validated plan deterministically across CSV chunks.
5. Re-profile the resulting dataset and run before/after integrity and healthcare-semantic evaluation.
6. Send the next planning request the latest aggregate profile, validation feedback, and compact evaluation summary.
7. Continue until the LLM returns `stop=true`, execution/validation fails, or the configured iteration budget is exhausted.

The next iteration reads the previous iteration's processed output, not the original source. Each iteration writes to a separate output directory. The original source file is retained as the baseline for final integrity comparison.

## Convergence and safety

The planner returns:
- `stop`: whether another refinement round should be skipped.
- `readiness_status`: `ideal`, `needs_work`, `blocked`, or `not_assessed`.
- `stop_reason`: a short explanation.
- `actions`: the next incremental, allow-listed action set.

An empty action list requires `stop=true`. The model must not claim `ideal` merely because the action catalog is limited. If no safe justified action remains, it should report `blocked`, not `ideal`.

The loop is bounded by `TRIPPINNI_PREPROCESSING_MAX_ITERATIONS` (default: 5). This is a hard safety limit against runaway calls and repeated transformations. Reaching the limit does not imply that the dataset is ideal; the audit records `max_iterations_reached` and preserves the model's readiness assessment.

LLM feedback contains aggregate profiling and evaluation metadata, not row-level issue details or clinical notes. The LLM is called once per planning round, never inside the chunk-processing loop. Python validates and executes all actions. Approval-required actions remain fail-closed unless explicitly approved.

## Important interpretation

“Ready” or “ideal” is the planner's assessment against the configured preprocessing objective and available action catalog. It is not proof of clinical validity, absence of bias, statistical adequacy, or fitness for a particular downstream model. Those claims require task-specific validation, domain review, and evaluation on the full intended dataset.

The workflow remains bounded to the configured profiling/preprocessing row prefix (20,000 by default in the current project configuration). Findings are therefore sample-scoped.
