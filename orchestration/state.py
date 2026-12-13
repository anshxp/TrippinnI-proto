"""Serializable workflow state shared by TrippinnI LangGraph nodes.

Only aggregate metadata, file paths, validated plans and execution summaries
belong in this state. Patient-level rows/DataFrames must remain in the local
processing layer and must never be checkpointed or sent to hosted providers.
"""
from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    # Run identity and immutable configuration
    run_id: str
    dataset_path: str
    output_dir: str
    max_files: int
    max_plan_retries: int
    max_correction_attempts: int
    profile_max_rows: int

    # Dataset-level context
    discovered_files: dict[str, str]
    remaining_tables: list[str]
    completed_tables: list[dict[str, Any]]
    selected_tables: list[str]
    global_schema_map: dict[str, Any]
    initial_profile_summaries: dict[str, Any]

    # Current table
    current_table: str
    current_source_path: str
    current_table_profile: dict[str, Any]
    selection_rationale: str

    # Planning and validation
    preprocessing_plan: dict[str, Any]
    plan_validation: dict[str, Any]
    plan_attempts: int
    correction_attempts: int
    approval_required: bool
    approval_status: str

    # Execution and evaluation
    execution_result: dict[str, Any]
    post_profile: dict[str, Any]
    evaluation_result: dict[str, Any]
    audit_path: str

    # Control and observability
    errors: list[str]
    stop_reason: str
    status: str
