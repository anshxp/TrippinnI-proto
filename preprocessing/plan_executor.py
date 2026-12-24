"""Deterministic execution of a previously validated table-level action plan."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.registry import build_action_registry, profile_dataframe, validate_action_parameters


def is_protected_column(name: str) -> bool:
    """Conservative guard for identifiers and temporal fields."""
    token = "".join(ch for ch in str(name).casefold() if ch.isalnum())
    parts = str(name).casefold().replace("-", "_").split("_")
    known_compact_ids = {"id", "subjectid", "patientid", "hadmid", "stayid", "visitid", "encounterid", "rowid", "itemid", "caregiverid", "orderid", "transferid", "specimenid", "labeventid", "microeventid"}
    if token in known_compact_ids or any(part in {"id", "identifier", "key", "timestamp", "datetime"} for part in parts):
        return True
    temporal = ("time", "date", "dob", "died", "charttime", "storetime", "intime", "outtime")
    return any(term in token for term in temporal)


def validate_table_plan(
    frame: pd.DataFrame,
    plan: dict[str, Any],
    *,
    allow_imputation: bool = False,
    chunk_execution: bool = False,
) -> dict[str, Any]:
    """Validate every planned action against the table schema and safety policy."""
    specs, _ = build_action_registry()
    spec_map = {item.name: item for item in specs}
    validated = []
    errors = []
    for index, item in enumerate(plan.get("actions", [])):
        name = item.get("action")
        parameters = item.get("parameters", {})
        spec = spec_map.get(name)
        if spec is None:
            errors.append({"index": index, "action": name, "error": "Action is not registered."})
            continue
        if name == "median_imputation" and not allow_imputation:
            errors.append({"index": index, "action": name, "error": "Imputation is disabled by configuration."})
            continue
        try:
            normalized = validate_action_parameters(
                frame,
                name,
                parameters,
                allow_small_sample=(
                    chunk_execution
                    and name == "isolation_forest_flags"
                    and bool((item.get("calibration") or {}).get("model_path"))
                ),
            )
            targets = []
            if "column" in normalized:
                targets.append(normalized["column"])
            targets.extend(normalized.get("columns", []))
            # Parsing a timestamp into a separate derived datetime column is safe:
            # the source field remains unchanged. Other transformations cannot target protected fields.
            protected_targets = [] if name == "parse_datetime_column" else targets
            protected = [column for column in protected_targets if is_protected_column(column)]
            if protected:
                raise ValueError(f"Protected identifier/time columns cannot be transformed: {protected}")
            validated.append({
                "action": name,
                "parameters": normalized,
                "rationale": str(item.get("rationale", "")),
                "requires_approval": bool(spec.requires_approval),
                "risk": spec.risk,
            })
        except (TypeError, ValueError) as exc:
            errors.append({"index": index, "action": name, "error": str(exc)})
    return {
        "valid": not errors,
        "actions": validated if not errors else [],
        "errors": errors,
        "approval_required": any(item["requires_approval"] for item in validated) if not errors else False,
    }


def execute_plan_on_dataframe(
    frame: pd.DataFrame,
    plan: dict[str, Any],
    *,
    archive_dir: str | Path,
    run_id: str,
    chunk_number: int,
    approved: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute all validated actions transactionally for one chunk.

    If any action fails, this chunk is returned unchanged. No LLM is called.
    """
    specs, handlers = build_action_registry()
    spec_map = {item.name: item for item in specs}
    validation = validate_table_plan(frame, plan, allow_imputation=True, chunk_execution=True)
    if not validation["valid"]:
        return frame.copy(deep=True), {
            "status": "failed", "error": "Plan no longer validates against this chunk.",
            "validation_errors": validation["errors"], "actions": [],
        }
    if validation["approval_required"] and not approved:
        return frame.copy(deep=True), {
            "status": "approval_required", "error": "Plan contains an action requiring approval.", "actions": [],
        }

    working = frame.copy(deep=True)
    events = []
    chunk_run_id = f"{run_id}_chunk_{chunk_number:06d}"
    original_actions = plan.get("actions", [])
    for index, item in enumerate(validation["actions"], start=1):
        original_item = original_actions[index - 1] if index - 1 < len(original_actions) else {}
        calibration = original_item.get("calibration")
        calibration_model = None
        if item["action"] == "isolation_forest_flags" and calibration and calibration.get("model_path"):
            import joblib
            calibration_model = joblib.load(calibration["model_path"])
        started = time.monotonic()
        action_id = uuid.uuid4().hex
        try:
            result = handlers[item["action"]](
                working,
                parameters=item["parameters"],
                archive_dir=Path(archive_dir),
                run_id=chunk_run_id,
                action_id=action_id,
                calibration=calibration,
                calibration_model=calibration_model,
            )
            if not isinstance(result, dict) or result.get("status") != "committed":
                raise RuntimeError(str(result.get("error", "Action did not commit.")) if isinstance(result, dict) else "Invalid handler result.")
            working = result.get("dataset", working)
            events.append({
                "action": item["action"],
                "parameters": item["parameters"],
                "rationale": item["rationale"],
                "calibration": calibration,
                "status": "committed",
                "summary": result.get("summary", ""),
                "changed_records": int(result.get("changed_records", 0)),
                "details": result.get("details", {}),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            })
        except Exception as exc:
            return frame.copy(deep=True), {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "actions": events + [{"action": item["action"], "status": "failed", "error": str(exc)}],
            }
    return working, {
        "status": "completed",
        "actions": events,
        "committed_actions": sum(event["status"] == "committed" for event in events),
        "final_profile": profile_dataframe(working),
    }
