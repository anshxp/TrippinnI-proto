"""Generate structured, allow-listed incremental preprocessing plans."""
from __future__ import annotations

import json
from typing import Any

from preprocessing.agent import ActionSpec


def generate_table_plan(
    provider: Any,
    profile: dict[str, Any],
    actions: list[ActionSpec],
    *,
    max_actions: int = 3,
    validation_feedback: str | None = None,
    context_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask the hosted model for the next incremental table-level plan in one request.

    The prompt contains aggregate profile metadata and action schemas only.
    No patient-level rows or clinical notes are included.
    """
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    catalog = [
        {
            "name": item.name,
            "module": item.module,
            "description": item.description,
            "risk": item.risk,
            "requires_approval": item.requires_approval,
            "parameter_schema": item.parameter_schema or {"type": "object"},
        }
        for item in actions
    ]
    prompt = (
        "You are TrippinnI's EHR preprocessing planning agent. Create one "
        "coherent incremental preprocessing plan for the CURRENT table state. Return JSON only with keys "
        "actions, rationale, stop, readiness_status, stop_reason. readiness_status must be ideal, needs_work, "
        "blocked, or not_assessed. Set stop=true only when the current dataset is satisfactory for the stated "
        "objective (ideal), or when no safe justified action remains (blocked); do not claim ideal merely because "
        "the available action catalog is limited. If needs_work, set stop=false and propose the next incremental "
        "actions. actions must be a list of at most "
        f"{max_actions} objects, each containing action, parameters, rationale. "
        "Every action must exactly match an available action and its parameter "
        "schema. Do not invent actions or columns. Preserve identifiers, primary/"
        "foreign keys, timestamps, temporal ordering, repeated measurements and "
        "clinical meaning. Prefer flagging over deleting or overwriting. Do not "
        "select an action when evidence is insufficient. Actions requiring human "
        "approval must remain marked as such. Reassess prior actions and evaluation feedback each round; do not repeat actions unless the latest evidence justifies them. An empty actions list is valid only when stop=true.\n"
        "TABLE_PROFILE=" + json.dumps(profile, ensure_ascii=False, separators=(",", ":"), default=str) +
        "\nAVAILABLE_ACTIONS=" + json.dumps(catalog, ensure_ascii=False, separators=(",", ":"), default=str) +
        "\nCONTEXT_METADATA=" + json.dumps(context_metadata or {}, ensure_ascii=False, separators=(",", ":"), default=str) +
        "\nVALIDATION_FEEDBACK=" + json.dumps(validation_feedback or "", ensure_ascii=False)
    )
    raw = provider.generate_json(prompt, max_output_tokens=4096)
    try:
        result = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Table planner returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise ValueError("Table plan must be a JSON object.")
    planned = result.get("actions", [])
    if not isinstance(planned, list):
        raise ValueError("Table plan 'actions' must be a list.")
    if len(planned) > max_actions:
        raise ValueError(f"Table plan exceeds the maximum of {max_actions} actions.")
    for index, item in enumerate(planned):
        if not isinstance(item, dict):
            raise ValueError(f"Plan action at index {index} must be an object.")
        if not isinstance(item.get("action"), str):
            raise ValueError(f"Plan action at index {index} must have a string action name.")
        if not isinstance(item.get("parameters", {}), dict):
            raise ValueError(f"Plan action at index {index} parameters must be an object.")
    result["actions"] = planned
    result["rationale"] = str(result.get("rationale", ""))
    result["stop"] = bool(result.get("stop", False))
    readiness = str(result.get("readiness_status", "not_assessed")).strip().lower()
    if readiness not in {"ideal", "needs_work", "blocked", "not_assessed"}:
        readiness = "not_assessed"
    result["readiness_status"] = readiness
    result["stop_reason"] = str(result.get("stop_reason", ""))
    if not result["actions"] and not result["stop"]:
        raise ValueError("Planner must set stop=true when it proposes no actions.")
    if result["stop"] and readiness not in {"ideal", "blocked"}:
        raise ValueError("Planner must explicitly report readiness_status='ideal' or 'blocked' when stopping.")
    if result["stop"] and result["actions"]:
        raise ValueError("Planner must not stop while proposing actions; execute them and reassess in the next round.")
    if result["stop"] and readiness == "needs_work":
        raise ValueError("Planner cannot stop with readiness_status='needs_work'.")
    if not result["stop"] and readiness in {"ideal", "blocked"}:
        raise ValueError("Planner must stop when readiness_status is ideal or blocked.")
    return result
