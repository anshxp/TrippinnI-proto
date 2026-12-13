# TrippinnI LangGraph orchestration

LangGraph owns workflow state, node execution, conditional routing and checkpoints. It does not transform patient rows. Existing profiling, provider routing, action registry, CSV execution and audit components remain the domain/execution layer.

Only aggregate profiles, schema metadata, paths, validated plans and compact results belong in graph state. Do not checkpoint patient-level DataFrames, direct identifiers or clinical notes.

## Workflow

```text
START -> initialize -> profile_dataset -> select_table (LLM)
  -> profile_table -> plan_table (one table-level plan)
  -> validate_plan (local allow-list/schema/protected-field checks)
       invalid -> bounded planning retry -> audit
       valid -> approve_plan -> execute_table (Python over all chunks)
  -> profile_after -> evaluate_table
       correction warranted and budget remains -> plan_table
       otherwise -> write_audit -> select_table (up to configured table limit)
  -> END
```

The normal path creates one plan per table, not one plan per chunk. Replanning is reserved for invalid plans or an explicit post-execution correction.

SQLite checkpoints are intended for local single-process development and demonstrations. A multi-worker production deployment should use a shared production checkpointer such as PostgreSQL.
