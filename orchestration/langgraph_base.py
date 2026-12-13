"""Composable LangGraph state machine for the TrippinnI workflow.

This is the orchestration foundation. Application-specific node handlers are
injected by the integration layer; LangGraph owns state transitions and
checkpointing, not the EHR data transformations themselves.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from langgraph.graph import END, START, StateGraph

from orchestration.state import WorkflowState

REQUIRED_NODE_NAMES = (
    "initialize",
    "profile_dataset",
    "select_table",
    "profile_table",
    "plan_table",
    "validate_plan",
    "approve_plan",
    "execute_table",
    "profile_after",
    "evaluate_table",
    "write_audit",
)


def _route_after_selection(state: WorkflowState) -> str:
    selected = state.get("current_table")
    remaining = state.get("remaining_tables", [])
    completed = state.get("completed_tables", [])
    limit = int(state.get("max_files", 5))
    if not selected or selected == "STOP" or selected not in remaining:
        return "end"
    if len(completed) >= limit:
        return "end"
    return "profile_table"


def _route_after_validation(state: WorkflowState) -> str:
    result = state.get("plan_validation") or {}
    if result.get("valid") is True:
        return "approve_plan"
    attempts = int(state.get("plan_attempts", 0))
    maximum = int(state.get("max_plan_retries", 1))
    return "plan_table" if attempts <= maximum else "write_audit"


def _route_after_approval(state: WorkflowState) -> str:
    if state.get("approval_required") is not True:
        return "execute_table"
    return "execute_table" if state.get("approval_status") == "approved" else "write_audit"


def _route_after_evaluation(state: WorkflowState) -> str:
    evaluation = state.get("evaluation_result") or {}
    attempts = int(state.get("correction_attempts", 0))
    maximum = int(state.get("max_correction_attempts", 0))
    if evaluation.get("correction_required") is True and attempts < maximum:
        return "plan_table"
    return "write_audit"


def _route_after_audit(state: WorkflowState) -> str:
    remaining = state.get("remaining_tables", [])
    completed = state.get("completed_tables", [])
    selected = state.get("selected_tables", [])
    maximum = int(state.get("max_files", 5))
    if remaining and len(selected) < maximum:
        return "select_table"
    return "end"


def build_workflow_graph(
    node_handlers: Mapping[str, Callable[[WorkflowState], dict[str, Any]]],
    *,
    checkpointer: Any | None = None,
):
    """Build and compile the workflow using injected application node handlers.

    All required handlers must be supplied. This prevents a graph from silently
    running placeholder/no-op nodes in a production workflow.
    """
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
    builder.add_conditional_edges(
        "select_table",
        _route_after_selection,
        {"profile_table": "profile_table", "end": END},
    )
    builder.add_edge("profile_table", "plan_table")
    builder.add_edge("plan_table", "validate_plan")
    builder.add_conditional_edges(
        "validate_plan",
        _route_after_validation,
        {"approve_plan": "approve_plan", "plan_table": "plan_table", "write_audit": "write_audit"},
    )
    builder.add_conditional_edges(
        "approve_plan",
        _route_after_approval,
        {"execute_table": "execute_table", "write_audit": "write_audit"},
    )
    builder.add_edge("execute_table", "profile_after")
    builder.add_edge("profile_after", "evaluate_table")
    builder.add_conditional_edges(
        "evaluate_table",
        _route_after_evaluation,
        {"plan_table": "plan_table", "write_audit": "write_audit"},
    )
    builder.add_edge("write_audit", "select_table")
    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_sqlite_checkpointer(path: str | Path) -> Iterator[Any]:
    """Open a durable local SQLite checkpointer for a single-process workflow.

    SQLite is appropriate for local development/interview demos. It is not a
    multi-worker production persistence backend; use PostgreSQL for that case.
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "SQLite checkpointing requires langgraph-checkpoint-sqlite. "
            "Install the project requirements."
        ) from exc

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        yield saver
