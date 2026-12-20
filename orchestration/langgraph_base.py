"""Composable LangGraph state machine for the TrippinnI workflow."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from langgraph.graph import END, START, StateGraph
from orchestration.state import WorkflowState

REQUIRED_NODE_NAMES = (
    "initialize", "profile_dataset", "select_table", "profile_table",
    "plan_table", "validate_plan", "approve_plan", "execute_table",
    "profile_after", "evaluate_table", "write_audit", "evaluate_cross_table_integrity",
)


def _route_after_selection(state: WorkflowState) -> str:
    selected = state.get("current_table")
    remaining = state.get("remaining_tables", [])
    completed = state.get("completed_tables", [])
    if not selected or selected == "STOP" or selected not in remaining:
        return "cross_table_integrity"
    if len(completed) >= int(state.get("max_files", 5)):
        return "cross_table_integrity"
    return "profile_table"


def _route_after_validation(state: WorkflowState) -> str:
    plan = state.get("preprocessing_plan") or {}
    attempts = int(state.get("plan_attempts_this_iteration", state.get("plan_attempts", 0)))
    max_retries = int(state.get("max_plan_retries", 1))
    if plan.get("planner_error"):
        if plan.get("planner_error_retryable") is True and attempts <= max_retries:
            return "plan_table"
        return "write_audit"

    if plan.get("stop") is True and not plan.get("actions"):
        evaluation = state.get("evaluation_result") or {}
        gate = evaluation.get("evaluation_gate") or {}
        execution = state.get("execution_result") or {}
        # Once a table has a completed execution, a blocked no-op plan can end
        # the loop. On the first round, still materialize the no-op output so
        # that before/after evaluation and downstream consumers have an artifact.
        if execution.get("status") == "completed":
            if plan.get("readiness_status") == "blocked":
                return "write_audit"
            # Do not let an LLM's empty "ideal" plan bypass a failed integrity gate.
            if not gate.get("correction_required"):
                return "write_audit"

    valid = (state.get("plan_validation") or {}).get("valid") is True
    if valid:
        return "approve_plan"
    return "plan_table" if attempts <= max_retries else "write_audit"


def _route_after_approval(state: WorkflowState) -> str:
    if state.get("approval_required") is not True:
        return "execute_table"
    return "execute_table" if state.get("approval_status") == "approved" else "write_audit"


def _route_after_evaluation(state: WorkflowState) -> str:
    execution = state.get("execution_result") or {}
    if execution.get("status") != "completed":
        return "write_audit"

    evaluation = state.get("evaluation_result") or {}
    gate = evaluation.get("evaluation_gate") or {}
    if not gate.get("evaluation_completed"):
        return "write_audit"

    iteration = int(state.get("table_iteration", 0))
    maximum = int(state.get("max_table_iterations", 1))
    if gate.get("correction_required"):
        return "plan_table" if iteration < maximum else "write_audit"

    plan = state.get("preprocessing_plan") or {}
    if plan.get("stop") is True or not plan.get("actions"):
        return "write_audit"
    return "plan_table" if iteration < maximum else "write_audit"


def _route_after_audit(state: WorkflowState) -> str:
    if state.get("remaining_tables") and len(state.get("selected_tables", [])) < int(state.get("max_files", 5)):
        return "select_table"
    return "cross_table_integrity"


def build_workflow_graph(
    node_handlers: Mapping[str, Callable[[WorkflowState], dict[str, Any]]],
    *,
    checkpointer: Any | None = None,
):
    """Compile the graph using real application handlers; no placeholder nodes."""
    missing = sorted(set(REQUIRED_NODE_NAMES) - set(node_handlers))
    extra = sorted(set(node_handlers) - set(REQUIRED_NODE_NAMES))
    if missing:
        raise ValueError(f"Missing LangGraph node handlers: {missing}")
    if extra:
        raise ValueError(f"Unknown LangGraph node handlers: {extra}")

    builder = StateGraph(WorkflowState)
    for name in REQUIRED_NODE_NAMES:
        builder.add_node(name, node_handlers[name])
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "profile_dataset")
    builder.add_edge("profile_dataset", "select_table")
    builder.add_conditional_edges("select_table", _route_after_selection, {"profile_table": "profile_table", "cross_table_integrity": "evaluate_cross_table_integrity"})
    builder.add_edge("profile_table", "plan_table")
    builder.add_edge("plan_table", "validate_plan")
    builder.add_conditional_edges("validate_plan", _route_after_validation, {
        "approve_plan": "approve_plan", "plan_table": "plan_table", "write_audit": "write_audit"
    })
    builder.add_conditional_edges("approve_plan", _route_after_approval, {
        "execute_table": "execute_table", "write_audit": "write_audit"
    })
    builder.add_edge("execute_table", "profile_after")
    builder.add_edge("profile_after", "evaluate_table")
    builder.add_conditional_edges("evaluate_table", _route_after_evaluation, {
        "plan_table": "plan_table", "write_audit": "write_audit"
    })
    builder.add_conditional_edges("write_audit", _route_after_audit, {"select_table": "select_table", "cross_table_integrity": "evaluate_cross_table_integrity"})
    builder.add_edge("evaluate_cross_table_integrity", END)
    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_sqlite_checkpointer(path: str | Path) -> Iterator[Any]:
    """Open a local SQLite checkpoint saver (single-process demo/development)."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise RuntimeError("Install langgraph-checkpoint-sqlite to use SQLite checkpoints.") from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    with SqliteSaver.from_conn_string(str(target)) as saver:
        yield saver
