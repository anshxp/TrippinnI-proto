# TrippinnI LangGraph orchestration

## Design boundary

LangGraph is the workflow orchestrator. It owns workflow state, node execution,
conditional routing and checkpoints. It does not profile or transform patient
rows itself. The existing TrippinnI profiling, LLM provider, action registry,
CSV execution and audit components remain the domain/execution layer.

Workflow state is restricted to aggregate profiles, schema metadata, paths,
validated action plans, compact execution results and audit references. Do not
place patient-level DataFrames, direct identifiers or clinical notes in graph
state or hosted LLM prompts.

## Planned graph

```text
START
  -> initialize
  -> profile_dataset
  -> select_table (dataset-level LLM decision)
  -> profile_table
  -> plan_table (one table-level structured plan)
  -> validate_plan (local allow-list/schema/protected-field validation)
       invalid -> bounded plan retry -> audit
       valid -> approve_plan
  -> execute_table (deterministic Python; same plan applied to each chunk)
  -> profile_after
  -> evaluate_table
       correction warranted and budget remains -> plan_table
       otherwise -> write_audit
  -> select_table (next table, up to configured limit)
  -> END
```

The normal path generates a plan once per table. Replanning is reserved for
validation correction or an explicit post-execution evaluation failure; it is
not performed for each CSV chunk.

## Checkpointing

The foundation provides SQLite checkpointing for local development and
single-process demonstrations. Each run must use a stable, unique
`thread_id`. Checkpoint state contains metadata only. A multi-worker
production deployment should use a production-grade shared checkpointer such
as PostgreSQL rather than a local SQLite file.

## Integration sequence

1. Establish graph state, graph topology, checkpoint storage and graph tests.
2. Adapt dataset selection and table profiling into graph nodes.
3. Generate and validate a table-level plan.
4. Execute validated actions deterministically over bounded CSV chunks.
5. Re-profile, evaluate, audit and add resumable CLI entry points.

The first stage deliberately does not switch the existing CLI to LangGraph.
The integration is enabled only after the node adapters and regression tests
are complete.
