"""Serializable metadata-only state shared by TrippinnI LangGraph nodes."""
from __future__ import annotations
from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    run_id: str
    source_files: dict[str, str]
    run_config: dict[str, Any]
    dataset_path: str
    output_dir: str
    max_files: int
    max_plan_retries: int
    max_correction_attempts: int
    profile_max_rows: int
    discovered_files: dict[str, str]
    remaining_tables: list[str]
    completed_tables: list[dict[str, Any]]
    selected_tables: list[str]
    global_schema_map: dict[str, Any]
    initial_profile_summaries: dict[str, Any]
    current_table: str
    current_source_path: str
    current_working_path: str
    max_table_iterations: int
    table_iteration: int
    iteration_history: list[dict[str, Any]]
    selection_history: list[dict[str, Any]]
    current_table_profile: dict[str, Any]
    before_profile: dict[str, Any]
    before_profile_path: str
    profile_sampling: dict[str, Any]
    post_profile_path: str
    plan_path: str
    validated_plan_path: str
    selection_provider: str
    selection_model: str
    schema_map_path: str
    initial_profile_path: str
    last_table_audit: str
    selection_rationale: str
    preprocessing_plan: dict[str, Any]
    plan_validation: dict[str, Any]
    plan_attempts: int
    plan_attempts_this_iteration: int
    correction_attempts: int
    approval_required: bool
    approval_status: str
    execution_result: dict[str, Any]
    post_profile: dict[str, Any]
    evaluation_result: dict[str, Any]
    cross_table_integrity: dict[str, Any]
    cross_table_integrity_path: str
    audit_path: str
    errors: list[str]
    stop_reason: str
    status: str
