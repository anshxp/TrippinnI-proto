"""Generate structured, allow-listed incremental preprocessing plans."""
from __future__ import annotations

import json
from typing import Any

from preprocessing.agent import ActionSpec
from preprocessing.plan_executor import is_protected_column


_OUTLIER_ACTIONS = {"flag_iqr_outliers", "isolation_forest_flags"}


def _parse_and_validate_plan(raw: str, *, max_actions: int) -> dict[str, Any]:
    """Parse and enforce the complete planner response contract."""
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


def _outlier_column_policy(profile: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return numeric columns eligible for outlier analysis and protected numeric columns."""
    columns = profile.get("columns") or {}
    numeric = [
        (str(name), details)
        for name, details in columns.items()
        if isinstance(details, dict) and "numeric_summary" in details
    ]
    protected = sorted(
        name for name, details in numeric
        if is_protected_column(name)
        or details.get("semantic_type") != "numeric"
    )
    eligible = sorted(name for name, _ in numeric if name not in protected)
    return eligible, protected


def _planner_action_catalog(
    actions: list[ActionSpec],
    eligible_numeric_columns: list[str],
) -> list[dict[str, Any]]:
    """Constrain outlier action schemas to safe columns before calling the LLM."""
    catalog = []
    for item in actions:
        if item.name in _OUTLIER_ACTIONS and not eligible_numeric_columns:
            # Do not expose an unusable action when the table has no safe targets.
            continue

        schema = json.loads(json.dumps(item.parameter_schema or {"type": "object"}))
        if item.name == "flag_iqr_outliers":
            properties = schema.setdefault("properties", {})
            if "column" in properties:
                properties["column"]["enum"] = eligible_numeric_columns
            if "columns" in properties:
                properties["columns"].setdefault("items", {})["enum"] = eligible_numeric_columns
        elif item.name == "isolation_forest_flags":
            properties = schema.setdefault("properties", {})
            properties.setdefault("columns", {}).setdefault("items", {})[
                "enum"
            ] = eligible_numeric_columns

        catalog.append({
            "name": item.name,
            "module": item.module,
            "description": item.description,
            "risk": item.risk,
            "requires_approval": item.requires_approval,
            "parameter_schema": schema,
        })
    return catalog


def generate_table_plan(
    provider: Any,
    profile: dict[str, Any],
    actions: list[ActionSpec],
    *,
    max_actions: int = 3,
    validation_feedback: str | None = None,
    context_metadata: dict[str, Any] | None = None,
    max_response_corrections: int = 1,
) -> dict[str, Any]:
    """Generate a validated plan, allowing one bounded correction of malformed output.

    Only response-contract failures are corrected here. Provider/network exceptions
    propagate unchanged so the orchestration layer can apply its separate transient
    provider retry policy. No action is executed by this function.
    """
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    if max_response_corrections < 0:
        raise ValueError("max_response_corrections cannot be negative")

    eligible_numeric_columns, protected_numeric_columns = _outlier_column_policy(profile)
    catalog = _planner_action_catalog(actions, eligible_numeric_columns)
    base_prompt = (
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
        "approval must remain marked as such. Reassess prior actions and evaluation feedback each round; do not repeat actions unless the latest evidence justifies them. An empty actions list is valid only when stop=true. "
        "CRITICAL OUTLIER POLICY: For flag_iqr_outliers and isolation_forest_flags, "
        "you may select columns ONLY from OUTLIER_ELIGIBLE_NUMERIC_COLUMNS below. "
        "Their parameter schemas also enumerate the permitted columns. Never use "
        "identifiers, keys, dates, timestamps, codes, sequences, versions, years, "
        "flags, or other protected columns for outlier detection, even if they are numeric. "
        "If the eligible list is "
        "empty, both outlier actions are intentionally absent from AVAILABLE_ACTIONS. "
        "Do not infer eligibility from numeric dtype.\n"
        "TABLE_PROFILE=" + json.dumps(profile, ensure_ascii=False, separators=(",", ":"), default=str) +
        "\nOUTLIER_ELIGIBLE_NUMERIC_COLUMNS=" + json.dumps(eligible_numeric_columns, ensure_ascii=False) +
        "\nPROTECTED_NUMERIC_COLUMNS=" + json.dumps(protected_numeric_columns, ensure_ascii=False) +
        "\nAVAILABLE_ACTIONS=" + json.dumps(catalog, ensure_ascii=False, separators=(",", ":"), default=str) +
        "\nCONTEXT_METADATA=" + json.dumps(context_metadata or {}, ensure_ascii=False, separators=(",", ":"), default=str)
    )

    correction_feedback = validation_feedback or ""
    for correction_index in range(max_response_corrections + 1):
        prompt = (
            base_prompt
            + "\nVALIDATION_FEEDBACK="
            + json.dumps(correction_feedback, ensure_ascii=False)
        )
        # Keep provider exceptions outside the response-validation handler. The
        # caller must be able to distinguish transport failures from bad model output.
        raw = provider.generate_json(prompt, max_output_tokens=4096)
        try:
            plan = _parse_and_validate_plan(raw, max_actions=max_actions)
        except ValueError as exc:
            if correction_index >= max_response_corrections:
                raise
            correction_feedback = (
                "Your previous response violated the required plan contract. "
                f"Validation error: {exc}. Return a corrected JSON object only. "
                "Do not weaken the contract: stop=true requires an empty actions list "
                "and readiness_status ideal or blocked; stop=false requires at least "
                "one action and readiness_status needs_work or not_assessed."
            )
            continue

        plan["response_correction_attempts"] = correction_index
        return plan

    raise RuntimeError("Planner response correction loop exited unexpectedly.")
