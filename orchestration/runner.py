"""LangGraph-backed sequential EHR preprocessing workflow."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config
from orchestration.langgraph_base import build_workflow_graph, open_sqlite_checkpointer
from preprocessing.agent import HostedLLMPlanner
from preprocessing.plan_executor import validate_table_plan
from preprocessing.planned_csv_runtime import run_csv_with_plan
from preprocessing.registry import build_action_registry, profile_dataframe
from preprocessing.table_plan import generate_table_plan
from context.semantic_context import SemanticContextBuilder
from context.knowledge_graph import KnowledgeGraphBuilder
from detectors.cross_table_integrity_detector import CrossTableIntegrityDetector
from quality.healthcare_semantic import HealthcareSemanticValidator
from quality.preprocessing_integrity import PreprocessingIntegrityEvaluator


def _summarize_provider_events(path: Path) -> dict[str, Any]:
    """Summarize the append-only provider event log without loading prompts or secrets."""
    event_counts: dict[str, int] = {}
    provider_counts: dict[str, int] = {}
    request_ids = set()
    failed = fallback = retries = cooldowns = 0
    if path.is_file():
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                name = str(event.get("event", "unknown"))
                provider = str(
                    event.get("attempted_provider")
                    or event.get("selected")
                    or event.get("from_provider")
                    or event.get("provider")
                    or "unknown"
                )
                event_counts[name] = event_counts.get(name, 0) + 1
                provider_counts[provider] = provider_counts.get(provider, 0) + 1
                if event.get("request_id"):
                    request_ids.add(event["request_id"])
                failed += int(name == "provider_failed")
                fallback += int(name == "provider_fallback")
                retries += int(name == "rate_limit_retry")
                cooldowns += int(name == "provider_cooldown")
    return {
        "event_log": str(path),
        "event_count": sum(event_counts.values()),
        "request_count": len(request_ids),
        "event_counts": event_counts,
        "provider_event_counts": provider_counts,
        "provider_failures": failed,
        "provider_fallbacks": fallback,
        "rate_limit_retries": retries,
        "provider_cooldowns": cooldowns,
    }


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True only for provider failures that may clear on a bounded retry."""
    message = f"{type(exc).__name__}: {exc}".casefold()
    transient_markers = (
        "connectionerror",
        "connection error",
        "connection refused",
        "connection reset",
        "connection aborted",
        "network is unreachable",
        "no route to host",
        "remote end closed",
        "failed to resolve",
        "name resolution",
        "getaddrinfo",
        "temporary failure",
        "temporarily unavailable",
        "timed out",
        "timeout",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "http 502",
        "http 503",
        "http 504",
        "status_code=502",
        "status_code=503",
        "status_code=504",
    )
    return any(marker in message for marker in transient_markers)


def _derive_evaluation_gate(data_quality: dict[str, Any]) -> dict[str, Any]:
    """Decide convergence from completed before/after evidence, not LLM readiness alone."""
    if data_quality.get("status") != "completed":
        return {
            "status": "evaluation_failed", "evaluation_completed": False,
            "correction_required": False, "convergence_allowed": False,
            "material_integrity_issues": [], "new_semantic_issues": {},
            "reason": "Data-quality evaluation did not complete; readiness cannot be established.",
        }
    integrity = data_quality.get("integrity") or {}
    material = [issue for issue in (integrity.get("issues") or [])
                if str(issue.get("severity", "")).upper() in {"HIGH", "CRITICAL"}]
    severity_counts = integrity.get("severity_counts") or {}
    material_issue_count = int(severity_counts.get("HIGH", 0)) + int(severity_counts.get("CRITICAL", 0))
    if not severity_counts:
        material_issue_count = len(material)
    semantic_delta = data_quality.get("semantic_issue_count_delta") or {}
    new_semantic = {name: int(counts.get("count_delta", 0))
                    for name, counts in semantic_delta.items()
                    if int(counts.get("count_delta", 0)) > 0}
    correction_required = bool(material_issue_count or new_semantic)
    return {
        "status": "regression_detected" if correction_required else "clear",
        "material_integrity_issue_count": material_issue_count,
        "evaluation_completed": True,
        "correction_required": correction_required,
        "convergence_allowed": not correction_required,
        "material_integrity_issues": [
            {"issue_type": issue.get("issue_type"), "severity": issue.get("severity"),
             "column": issue.get("column")} for issue in material
        ],
        "new_semantic_issues": new_semantic,
        "reason": ("New material integrity or semantic regressions require another planning round."
                   if correction_required else "No new material integrity or semantic regressions were detected."),
    }


def run_langgraph_dataset_workflow(
    files: dict[str, str | Path],
    output_dir: str | Path,
    *,
    profile_reports: dict[str, dict] | None = None,
    pipeline=None,
    max_files: int = 5,
    resume_run_id: str | None = None,
) -> dict[str, Any]:
    """Run sequential table selection and bounded iterative preprocessing per table."""
    from llm_guided.dataset_runner import (
        _compact_completed_profile,
        _compact_initial_profile,
        _profile_prefix,
        _select_next_file,
        _write_json,
        read_prefix,
        read_profile_sample,
        build_global_schema_map,
    )
    from llm_guided.pipeline import LLMGuidedPipeline
    from llm_guided.providers import ProviderRouter

    if max_files < 1:
        raise ValueError("max_files must be positive")
    if not files:
        raise ValueError("No source files were supplied.")
    if int(config.PREPROCESSING_MAX_ROWS) < 1:
        raise ValueError("PREPROCESSING_MAX_ROWS must be a positive integer.")
    if resume_run_id is not None:
        if not resume_run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in resume_run_id):
            raise ValueError("resume_run_id must contain only letters, digits, underscores, and hyphens.")
        run_id = resume_run_id
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    output = Path(output_dir)
    guidance_dir = output / "guidance"
    run_root = guidance_dir / "runs" / run_id
    profile_dir = run_root / "profiling"
    processing_dir = run_root / "sequential_preprocessing"
    audit_dir = run_root / "audit"
    for directory in (profile_dir, processing_dir, audit_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selector = pipeline or LLMGuidedPipeline()
    action_provider = (
        ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER)
        if isinstance(selector.provider, ProviderRouter)
        else selector.provider
    )
    planner = HostedLLMPlanner(provider=action_provider)
    provider_event_path = audit_dir / "provider_events.jsonl"
    provider_event_summary_path = audit_dir / "provider_events_summary.json"
    for provider, component in (
        (selector.provider, "table_selection"),
        (action_provider, "preprocessing_planning"),
    ):
        if isinstance(provider, ProviderRouter):
            provider.set_audit_sink(
                provider_event_path, run_id=run_id, component=component
            )
    specs, _ = build_action_registry()
    if not config.PREPROCESSING_ALLOW_IMPUTATION:
        specs = [spec for spec in specs if spec.name != "median_imputation"]

    def initialize(state):
        return {
            "run_id": run_id,
            "max_files": max_files,
            "max_plan_retries": 1,
            "max_correction_attempts": 0,
            "max_table_iterations": max(1, int(config.PREPROCESSING_MAX_ITERATIONS)),
            "profile_max_rows": config.PROFILE_MAX_ROWS,
            "remaining_tables": sorted(files),
            "selected_tables": [],
            "selection_history": [],
            "completed_tables": [],
            "errors": [],
            "status": "running",
            "stop_reason": "",
        }

    def profile_dataset(state):
        schema_map = build_global_schema_map(files)
        initial_profiles = {
            table: _compact_initial_profile(profile_reports[table])
            for table in sorted(files)
            if profile_reports and isinstance(profile_reports.get(table), dict)
        }
        schema_path = run_root / "global_schema_map.json"
        initial_path = profile_dir / "initial_profile_summaries.json"
        _write_json(schema_path, schema_map)
        _write_json(initial_path, initial_profiles)
        return {
            "global_schema_map": schema_map,
            "schema_map_path": str(schema_path),
            "initial_profile_summaries": initial_profiles,
            "initial_profile_path": str(initial_path),
        }

    def select_table(state):
        if len(state.get("selected_tables", [])) >= max_files or not state.get("remaining_tables"):
            return {"current_table": "STOP", "stop_reason": "table_limit_or_no_remaining_tables"}
        try:
            decision = _select_next_file(
                selector,
                state.get("global_schema_map", {}),
                list(state.get("remaining_tables", [])),
                [_compact_completed_profile(item) for item in state.get("completed_tables", [])],
                state.get("initial_profile_summaries", {}),
            )
        except Exception as exc:
            if config.LLM_GUIDED_REQUIRE_ALL_TABLES and state.get("remaining_tables"):
                # A strict batch must not lose required tables because the
                # ordering provider is unavailable. Fall back to stable order.
                table = list(state["remaining_tables"])[0]
                decision = {
                    "selected_file": table,
                    "rationale": (
                        "Strict batch fallback: table-selection provider failed "
                        f"({type(exc).__name__}); selected the next remaining table "
                        "in deterministic catalog order."
                    ),
                    "selection_fallback": "provider_unavailable",
                }
                print(
                    f"[LANGGRAPH] table selection fallback after {type(exc).__name__}: {table}",
                    flush=True,
                )
            else:
                errors = list(state.get("errors", []))
                errors.append(f"__table_selection__: {type(exc).__name__}: {exc}")
                history = list(state.get("selection_history", []))
                history.append({"status": "failed", "stage": "table_selection",
                                "error": f"{type(exc).__name__}: {exc}"})
                print(f"[LANGGRAPH] table selection failed: {type(exc).__name__}: {exc}", flush=True)
                return {"current_table": "STOP", "stop_reason": "table_selection_failed",
                        "errors": errors, "selection_history": history}
        table = decision["selected_file"]
        if table == "STOP" and config.LLM_GUIDED_REQUIRE_ALL_TABLES:
            # Strict batch mode treats the LLM as an ordering assistant, not as
            # authority to omit required inputs. Continue with a stable fallback.
            remaining = list(state.get("remaining_tables", []))
            if remaining:
                table = remaining[0]
                decision["rationale"] = (
                    "Strict batch mode requires every allowlisted table to be attempted; "
                    "the LLM requested STOP, so the next remaining table was selected "
                    "in deterministic catalog order."
                )
                decision["selection_fallback"] = "required_table_exhaustion"
        if table == "STOP":
            history = list(state.get("selection_history", []))
            history.append({"status": "stopped", "stage": "table_selection",
                            "rationale": decision.get("rationale", "")})
            return {"current_table": "STOP", "stop_reason": "llm_selected_stop",
                    "selection_history": history}
        source = Path(files[table])
        selected = list(state.get("selected_tables", []))
        if table not in selected:
            selected.append(table)
        selection_history = list(state.get("selection_history", []))
        selection_history.append({"table": table, "status": "selected",
                                  "rationale": str(decision.get("rationale", "")),
                                  "provider": decision.get("provider"), "model": decision.get("model")})
        print(f"\n[LANGGRAPH] selected table {len(selected)}/{max_files}: {table}", flush=True)
        print(f"[LANGGRAPH] selection rationale: {decision.get('rationale', '')}", flush=True)
        return {
            "current_table": table,
            "current_source_path": str(source),
            "current_working_path": str(source),
            "selection_rationale": str(decision.get("rationale", "")),
            "selection_provider": decision.get("provider"),
            "selection_model": decision.get("model"),
            "selected_tables": selected,
            "selection_history": selection_history,
            "plan_attempts": 0,
            "plan_attempts_this_iteration": 0,
            "correction_attempts": 0,
            "table_iteration": 0,
            "iteration_history": [],
            "preprocessing_plan": {},
            "plan_validation": {},
            "approval_required": False,
            "approval_status": "not_required",
            "execution_result": {},
            "evaluation_result": {},
        }

    def profile_table(state):
        table = state["current_table"]
        frame, sampling_metadata = read_profile_sample(
            state["current_source_path"], config.PROFILE_MAX_ROWS
        )
        before = _profile_prefix(
            table, frame, "before_preprocessing", sampling_metadata
        )
        profile_path = profile_dir / f"{table}_before_profile.json"
        _write_json(profile_path, before)
        planning_profile = profile_dataframe(frame)
        del frame
        return {
            "current_table_profile": planning_profile,
            "current_working_path": state["current_source_path"],
            "table_iteration": 0,
            "iteration_history": [],
            "before_profile": before,
            "before_profile_path": str(profile_path),
            "profile_sampling": sampling_metadata,
        }

    def plan_table(state):
        table = state["current_table"]
        working_path = state.get("current_working_path") or state["current_source_path"]
        if (
            int(state.get("table_iteration", 0)) == 0
            and working_path == state["current_source_path"]
        ):
            frame = None
            planning_profile = state.get("current_table_profile") or {}
            sampling_metadata = state.get("profile_sampling") or {}
        else:
            frame, sampling_metadata = read_profile_sample(
                working_path, config.PROFILE_MAX_ROWS
            )
            planning_profile = profile_dataframe(frame)
        attempt = int(state.get("plan_attempts_this_iteration", 0)) + 1
        total_attempts = int(state.get("plan_attempts", 0)) + 1
        previous_validation = state.get("plan_validation") or {}
        evaluation = state.get("evaluation_result") or {}
        dq = evaluation.get("data_quality") or {}
        integrity = dq.get("integrity") or {}
        evaluation_feedback = {
            "execution_status": evaluation.get("execution_status"),
            "rows_before": evaluation.get("rows_before"),
            "rows_after": evaluation.get("rows_after"),
            "column_count_before": evaluation.get("column_count_before"),
            "column_count_after": evaluation.get("column_count_after"),
            "integrity_issue_count": integrity.get("issue_count"),
            "integrity_summary": integrity.get("summary"),
            "integrity_severity_counts": integrity.get("severity_counts", {}),
            "integrity_issue_type_counts": integrity.get("issue_type_counts", {}),
            "evaluation_gate": evaluation.get("evaluation_gate", {}),
            "semantic_issue_count_delta": dq.get("semantic_issue_count_delta", {}),
            "data_quality_status": dq.get("status", "unknown"),
        }
        previous_plan = state.get("preprocessing_plan") or {}
        validation_errors = (
            [] if previous_plan.get("planner_error")
            else previous_validation.get("errors", [])
        )
        feedback = json.dumps({
            "validation_errors": validation_errors,
            "previous_evaluation_summary": evaluation_feedback,
            "iteration": int(state.get("table_iteration", 0)),
            "max_iterations": int(config.PREPROCESSING_MAX_ITERATIONS),
            "previous_actions": (state.get("preprocessing_plan") or {}).get("actions", []),
        }, ensure_ascii=False, default=str)
        if not callable(getattr(action_provider, "generate_json", None)):
            plan = {
                "actions": [],
                "rationale": (
                    "The injected provider supports table selection but does not expose "
                    "the preprocessing-planning interface; using a safe no-op plan."
                ),
                "stop": True,
                "readiness_status": "blocked",
                "stop_reason": "planner_interface_unavailable",
                "planner_status": "unsupported_provider_interface",
            }
        else:
            try:
                plan = generate_table_plan(
                    action_provider,
                    planning_profile,
                    specs,
                    max_actions=3,
                    validation_feedback=feedback,
                    context_metadata={
                        "target_table": table,
                        "global_schema_map": state.get("global_schema_map", {}),
                        "profile_sampling": sampling_metadata,
                        "iteration": int(state.get("table_iteration", 0)) + 1,
                        "max_iterations": int(config.PREPROCESSING_MAX_ITERATIONS),
                        "preprocessing_objective": "Make the inspected table analysis-ready by addressing only evidenced, safely addressable data-quality issues while preserving identifiers, source clinical values, temporal structure, repeated measurements, and row semantics. Prefer diagnostic flags over destructive changes. Imputation remains disabled unless explicitly enabled and approved.",
                        "instruction": "Assess the CURRENT dataset after previous rounds. Declare ideal only when no further evidenced, safe, allow-listed action is justified for this objective. Declare blocked when material issues remain but no safe action is available. Otherwise propose the next incremental actions.",
                    },
                )
            except Exception as exc:
                retryable = _is_transient_provider_error(exc)
                plan = {
                    "actions": [],
                    "rationale": "Planner unavailable; no transformations were applied.",
                    "stop": True,
                    "planner_error": f"{type(exc).__name__}: {exc}",
                    "planner_error_retryable": retryable,
                    "readiness_status": "not_assessed",
                    "stop_reason": "provider_unavailable" if retryable else "planner_error",
                }
        if frame is not None:
            del frame
        if not plan.get("actions"):
            plan["stop"] = True
            plan.setdefault("readiness_status", "not_assessed")
            plan.setdefault(
                "stop_reason",
                ("provider_unavailable" if plan.get("planner_error_retryable") else "planner_error")
                if plan.get("planner_error") else "no_further_actions",
            )
        plan.update({
            "table": table,
            "iteration": int(state.get("table_iteration", 0)) + 1,
            "planner_provider": getattr(action_provider, "last_provider", None),
            "planner_model": getattr(action_provider, "last_model", None),
            "plan_attempt": attempt,
        })
        plan_path = audit_dir / f"{table}_iteration_{int(state.get('table_iteration', 0)) + 1:02d}_preprocessing_plan.json"
        _write_json(plan_path, plan)
        print(f"[LANGGRAPH] {table}: generated one table-level plan with {len(plan.get('actions', []))} action(s)", flush=True)
        return {
            "preprocessing_plan": plan,
            "plan_path": str(plan_path),
            "plan_attempts": total_attempts,
            "plan_attempts_this_iteration": attempt,
        }

    def validate_plan(state):
        table = state["current_table"]
        frame, validation_sampling = read_profile_sample(
            state.get("current_working_path") or state["current_source_path"],
            config.PROFILE_MAX_ROWS,
        )
        plan = dict(state.get("preprocessing_plan") or {})
        plan["validation_sampling"] = validation_sampling
        if plan.get("planner_error"):
            result = {
                "valid": False,
                "actions": [],
                "errors": [{"error": plan["planner_error"]}],
                "approval_required": False,
            }
        else:
            result = validate_table_plan(
                frame,
                plan,
                allow_imputation=config.PREPROCESSING_ALLOW_IMPUTATION,
            )
        if result["valid"]:
            plan = dict(state.get("preprocessing_plan") or {})
            plan["actions"] = result["actions"]
            for action in plan["actions"]:
                if action["action"] == "isolation_forest_flags":
                    import joblib
                    from sklearn.ensemble import IsolationForest
                    columns = action["parameters"]["columns"]
                    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
                    valid_rows = numeric.notna().all(axis=1)
                    model = IsolationForest(
                        n_estimators=100,
                        contamination=action["parameters"]["contamination"],
                        random_state=42,
                        n_jobs=1,
                    )
                    model.fit(numeric.loc[valid_rows])
                    import hashlib
                    model_signature = json.dumps(action["parameters"], sort_keys=True).encode("utf-8")
                    model_suffix = hashlib.sha256(model_signature).hexdigest()[:10]
                    model_path = audit_dir / f"{table}_isolation_forest_model_{model_suffix}.joblib"
                    joblib.dump(model, model_path)
                    action["calibration"] = {"model_path": str(model_path), "fit_rows": int(valid_rows.sum())}
                if action["action"] == "median_imputation":
                    column = action["parameters"]["column"]
                    non_missing = pd.to_numeric(frame[column], errors="coerce").dropna()
                    if non_missing.empty:
                        result["valid"] = False
                        result["errors"].append({"action": "median_imputation", "error": "Cannot calibrate an all-missing column."})
                        result["actions"] = []
                        result["approval_required"] = False
                        break
                    action["calibration"] = {"fill_value": float(non_missing.median())}
                if action["action"] == "flag_iqr_outliers":
                    bounds = {}
                    for column in action["parameters"]["columns"]:
                        q1 = frame[column].quantile(0.25)
                        q3 = frame[column].quantile(0.75)
                        spread = q3 - q1
                        if pd.notna(spread) and spread != 0:
                            bounds[column] = {
                                "lower": float(q1 - 1.5 * spread),
                                "upper": float(q3 + 1.5 * spread),
                            }
                        else:
                            bounds[column] = {"lower": None, "upper": None}
                    action["calibration"] = bounds
            validated_plan_path = audit_dir / (
                f"{table}_iteration_{int(state.get('table_iteration', 0)) + 1:02d}_validated_plan.json"
            )
            _write_json(validated_plan_path, plan)
            return {
                "preprocessing_plan": plan,
                "plan_validation": result,
                "approval_required": result["approval_required"],
                "validated_plan_path": str(validated_plan_path),
            }
        validated_plan_path = audit_dir / (
            f"{table}_iteration_{int(state.get('table_iteration', 0)) + 1:02d}_validated_plan.json"
        )
        _write_json(validated_plan_path, {
            "proposed_plan": state.get("preprocessing_plan") or {},
            "validation_result": result,
            "validated_actions": [],
        })
        print(f"[LANGGRAPH] {state['current_table']}: plan validation rejected: {result['errors']}", flush=True)
        return {"plan_validation": result, "validated_plan_path": str(validated_plan_path)}

    def approve_plan(state):
        if state.get("approval_required"):
            # Approval is deliberately fail-closed. A future UI/CLI approval
            # interaction can resume this graph with approval_status='approved'.
            status = state.get("approval_status", "pending")
            return {"approval_status": status}
        return {"approval_status": "not_required"}

    def execute_table(state):
        table = state["current_table"]
        try:
            result = run_csv_with_plan(
                state.get("current_working_path") or state["current_source_path"],
                plan=state.get("preprocessing_plan") or {"actions": []},
                output_dir=processing_dir / table / f"iteration_{int(state.get('table_iteration', 0)) + 1:02d}",
                chunksize=config.PREPROCESSING_CHUNK_SIZE,
                max_rows=config.PREPROCESSING_MAX_ROWS,
                archive_dir=processing_dir / table / "archive",
                run_id=run_id + "_" + table + f"_iteration_{int(state.get('table_iteration', 0)) + 1}",
                approved=state.get("approval_status") == "approved",
            )
        except Exception as exc:
            result = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "rows_processed": 0,
                "chunks_processed": 0,
                "failed_chunks": 0,
            }
        next_iteration = int(state.get("table_iteration", 0)) + (1 if result.get("status") == "completed" else 0)
        print(f"[LANGGRAPH] {table}: iteration={next_iteration} deterministic chunk execution {result.get('status')}; LLM calls in chunk loop=0", flush=True)
        update = {"execution_result": result, "table_iteration": next_iteration}
        if result.get("status") == "completed":
            # Retry budget is per planning round, while plan_attempts remains a
            # table-level total for auditability.
            update["plan_attempts_this_iteration"] = 0
        if result.get("status") == "completed" and result.get("output_file"):
            update["current_working_path"] = result["output_file"]
        return update

    def profile_after(state):
        table = state["current_table"]
        result = state.get("execution_result") or {}
        # Never label the original/current input as an after-profile when
        # execution failed or produced only diagnostic chunk artifacts.
        if result.get("status") != "completed":
            return {"post_profile": {}, "post_profile_path": ""}
        processed = result.get("output_file")
        if not processed or not Path(processed).is_file():
            return {"post_profile": {}, "post_profile_path": ""}
        frame = read_prefix(processed, config.PREPROCESSING_MAX_ROWS)
        after = _profile_prefix(table, frame, "after_preprocessing")
        del frame
        path = profile_dir / f"{table}_after_profile_iteration_{int(state.get('table_iteration', 0)):02d}.json"
        _write_json(path, after)
        return {"post_profile": after, "post_profile_path": str(path)}

    def evaluate_table(state):
        execution = state.get("execution_result") or {}
        before = state.get("before_profile") or {}
        after = state.get("post_profile") or {}
        before_columns = before.get("columns", {})
        after_columns = after.get("columns", {})
        evaluation = {
            "execution_status": execution.get("status", "unknown"),
            "rows_before": None,
            "rows_after": None,
            "column_count_before": len(before_columns),
            "column_count_after": len(after_columns),
            "row_count_preserved": None,
            "correction_required": False,
            "iteration": int(state.get("table_iteration", 0)),
            "max_iterations": int(config.PREPROCESSING_MAX_ITERATIONS),
            "evaluation_scope": "same_bounded_source_order_prefix_before_and_after",
            "evaluation_row_limit": int(config.PREPROCESSING_MAX_ROWS),
            "note": "The LLM reviews the latest profile and evaluation before deciding whether another bounded refinement round is justified. Clinical validity and statistical imputation quality require separate task-specific evaluation.",
        }

        processed_path = execution.get("output_file")
        source_path = state.get("current_source_path")
        if not processed_path or not source_path or not Path(processed_path).is_file():
            evaluation["data_quality"] = {
                "status": "not_evaluated",
                "reason": "A processed output file was not available.",
            }
            evaluation["evaluation_gate"] = _derive_evaluation_gate(evaluation["data_quality"])
            evaluation["correction_required"] = False
            return {"evaluation_result": evaluation}

        # Evaluate exactly the same bounded prefix on both sides. The CSV
        # reader explicitly preserves code-like identifiers as strings.
        table = state["current_table"]
        try:
            source_frame = read_prefix(source_path, config.PREPROCESSING_MAX_ROWS)
            processed_frame = read_prefix(processed_path, config.PREPROCESSING_MAX_ROWS)
            evaluation["rows_before"] = len(source_frame)
            evaluation["rows_after"] = len(processed_frame)
            evaluation["row_count_preserved"] = len(source_frame) == len(processed_frame)

            integrity = PreprocessingIntegrityEvaluator().evaluate(
                source_frame, processed_frame, table=table
            )
            semantic_validator = HealthcareSemanticValidator()
            semantic_before = semantic_validator.validate(source_frame, table=table)
            semantic_after = semantic_validator.validate(processed_frame, table=table)

            before_counts = {}
            after_counts = {}
            for issue in semantic_before.issues:
                before_counts[issue.issue_type] = before_counts.get(issue.issue_type, 0) + 1
            for issue in semantic_after.issues:
                after_counts[issue.issue_type] = after_counts.get(issue.issue_type, 0) + 1
            issue_types = sorted(set(before_counts) | set(after_counts))
            semantic_delta = {
                issue_type: {
                    "before_count": before_counts.get(issue_type, 0),
                    "after_count": after_counts.get(issue_type, 0),
                    "count_delta": after_counts.get(issue_type, 0) - before_counts.get(issue_type, 0),
                }
                for issue_type in issue_types
            }

            def compact_detector_result(result, issue_limit=100):
                payload = result.to_dict()
                all_issues = payload.get("issues", [])
                severity_counts = {}
                issue_type_counts = {}
                for issue in result.issues:
                    severity = str(getattr(issue, "severity", "UNKNOWN")).upper()
                    severity_counts[severity] = severity_counts.get(severity, 0) + 1
                    issue_type = str(getattr(issue, "issue_type", "unknown"))
                    issue_type_counts[issue_type] = issue_type_counts.get(issue_type, 0) + 1
                payload["severity_counts"] = severity_counts
                payload["issue_type_counts"] = issue_type_counts
                payload["total_issue_details"] = len(all_issues)
                payload["issues_truncated"] = len(all_issues) > issue_limit
                payload["issues"] = all_issues[:issue_limit]
                return payload

            data_quality = {
                "status": "completed",
                "scope": "same bounded source/output prefix",
                "row_limit": config.PREPROCESSING_MAX_ROWS,
                "issue_detail_limit_per_detector": 100,
                "integrity": compact_detector_result(integrity),
                "semantic_before": compact_detector_result(semantic_before),
                "semantic_after": compact_detector_result(semantic_after),
                "semantic_issue_count_delta": semantic_delta,
                "interpretation": (
                    "Semantic issue deltas are aggregate counts, not row-level adjudications. "
                    "Integrity checks are observational and never modify data."
                ),
            }
            del source_frame, processed_frame
        except Exception as exc:
            data_quality = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "scope": "same bounded source/output prefix",
                "row_limit": config.PREPROCESSING_MAX_ROWS,
            }

        dq_path = audit_dir / f"{table}_iteration_{int(state.get('table_iteration', 0)):02d}_data_quality_evaluation.json"
        data_quality["report_path"] = str(dq_path)
        _write_json(dq_path, data_quality)
        evaluation["data_quality"] = data_quality
        evaluation["evaluation_gate"] = _derive_evaluation_gate(data_quality)
        evaluation["correction_required"] = evaluation["evaluation_gate"]["correction_required"]

        history = list(state.get("iteration_history", []))
        history.append({
            "iteration": int(state.get("table_iteration", 0)),
            "execution_status": execution.get("status", "unknown"),
            "plan_action_count": len((state.get("preprocessing_plan") or {}).get("actions", [])),
            "plan_path": state.get("plan_path", ""),
            "profile_path": state.get("post_profile_path", ""),
            "evaluation_path": str(dq_path),
            "data_quality_status": (evaluation.get("data_quality") or {}).get("status", "unknown"),
        })
        return {"evaluation_result": evaluation, "iteration_history": history}

    def write_audit(state):
        table = state["current_table"]
        execution = state.get("execution_result") or {}
        status = execution.get("status", "not_executed")
        current_plan = state.get("preprocessing_plan") or {}
        if current_plan.get("planner_error"):
            # Preserve a successfully published prior iteration as partial output;
            # provider unavailability is not a data-quality failure.
            status = "partial" if execution.get("status") == "completed" else "blocked"
        elif state.get("approval_required") and state.get("approval_status") != "approved":
            status = "approval_required"
        elif not (state.get("plan_validation") or {}).get("valid", False):
            status = "failed"
        item = {
            "table": table,
            "status": status,
            "selection_rationale": state.get("selection_rationale", ""),
            "selection_provider": state.get("selection_provider"),
            "selection_model": state.get("selection_model"),
            "planner_provider": current_plan.get("planner_provider"),
            "planner_model": current_plan.get("planner_model"),
            "planner_error": current_plan.get("planner_error"),
            "planner_error_retryable": current_plan.get("planner_error_retryable", False),
            "failure_category": (
                "provider_unavailable" if current_plan.get("planner_error_retryable")
                else ("planner_error" if current_plan.get("planner_error") else None)
            ),
            "source_file": state.get("current_source_path"),
            "before_profile": state.get("before_profile_path"),
            "preprocessing_plan": state.get("plan_path"),
            "validated_preprocessing_plan": state.get("validated_plan_path"),
            "plan_validation": state.get("plan_validation"),
            "execution_report": execution.get("summary_report"),
            "processed_file": execution.get("output_file"),
            "after_profile": state.get("post_profile_path"),
            "rows_processed": execution.get("rows_processed", 0),
            "chunks_processed": execution.get("chunks_processed", 0),
            "failed_chunks": execution.get("failed_chunks", 0),
            "evaluation": state.get("evaluation_result", {}),
            "plan_action_count": len((state.get("preprocessing_plan") or {}).get("actions", [])),
            "table_iterations": int(state.get("table_iteration", 0)),
            "planner_rounds": int(state.get("plan_attempts", 0)),
            "iteration_history": state.get("iteration_history", []),
            "readiness_status": (
                "not_assessed"
                if not (state.get("evaluation_result") or {}).get("evaluation_gate", {}).get("evaluation_completed", False)
                else (
                    ("blocked" if current_plan.get("readiness_status") == "blocked" else "needs_work")
                    if (state.get("evaluation_result") or {}).get("evaluation_gate", {}).get("correction_required")
                    else current_plan.get("readiness_status", "not_assessed")
                )
            ),
            "stop_reason": (
                "evaluation_failed"
                if (state.get("evaluation_result") or {}).get("evaluation_gate", {}).get("status") == "evaluation_failed"
                else (
                    "evaluation_regression_unresolved_at_iteration_limit"
                    if int(state.get("table_iteration", 0)) >= int(config.PREPROCESSING_MAX_ITERATIONS)
                    and (state.get("evaluation_result") or {}).get("evaluation_gate", {}).get("correction_required")
                    else (current_plan.get("stop_reason") or "llm_converged_or_execution_stopped")
                )
            ),
            "llm_calls_during_chunk_execution": 0,
        }
        table_audit = audit_dir / f"{table}_audit.json"
        _write_json(table_audit, item)
        item["audit_path"] = str(table_audit)
        completed = list(state.get("completed_tables", []))
        completed.append({
            **item,
            "post_profile": state.get("post_profile", {}),
            "error": execution.get("error") or current_plan.get("planner_error"),
        })
        remaining = [name for name in state.get("remaining_tables", []) if name != table]
        errors = list(state.get("errors", []))
        if status not in {"completed"}:
            errors.append(f"{table}: {status}")
        print(f"[LANGGRAPH] {table}: table workflow finished with status={status}", flush=True)
        return {
            "completed_tables": completed,
            "remaining_tables": remaining,
            "errors": errors,
            "last_table_audit": str(table_audit),
        }

    def evaluate_cross_table_integrity(state):
        """Validate candidate relationships across successfully processed tables."""
        report = {
            "status": "not_assessed",
            "scope": "bounded prefixes of successfully processed table outputs",
            "row_limit": int(config.PREPROCESSING_MAX_ROWS),
            "fuzzy_matching_allowed": False,
            "datasets_loaded": 0,
            "candidate_relationships": 0,
            "validated_relationships": 0,
            "skipped_relationships": 0,
            "issue_count": 0,
            "issues": [],
            "statistics": {},
        }
        errors = list(state.get("errors", []))
        try:
            if not isinstance(profile_reports, dict) or not profile_reports:
                report["reason"] = (
                    "Original profile reports were not supplied; semantic relationship "
                    "candidates cannot be built reliably."
                )
            else:
                semantic_context = SemanticContextBuilder().build(profile_reports)
                knowledge_graph = KnowledgeGraphBuilder().build(semantic_context)
                datasets = {}
                unavailable = []
                for item in state.get("completed_tables", []):
                    table = item.get("table")
                    processed_path = item.get("processed_file")
                    if item.get("status") != "completed" or not processed_path:
                        unavailable.append({"table": table, "reason": "table_not_successfully_processed"})
                        continue
                    path = Path(processed_path)
                    if not path.is_file():
                        unavailable.append({"table": table, "reason": "processed_file_missing"})
                        continue
                    datasets[table] = read_prefix(path, config.PREPROCESSING_MAX_ROWS)

                detector_result = CrossTableIntegrityDetector().detect(
                    datasets,
                    knowledge_graph,
                    allow_fuzzy_matches=False,
                )
                detector_payload = detector_result.to_dict()
                statistics = detector_payload.get("statistics", {})
                report.update({
                    "status": "completed",
                    "datasets_loaded": len(datasets),
                    "candidate_relationships": int(statistics.get("candidate_relationships", 0)),
                    "validated_relationships": int(statistics.get("validated_relationships", 0)),
                    "skipped_relationships": int(statistics.get("skipped_relationships", 0)),
                    "issue_count": int(detector_result.issue_count),
                    "issues": detector_payload.get("issues", []),
                    "statistics": statistics,
                    "unavailable_tables": unavailable,
                    "relationship_graph": {
                        "node_count": len(knowledge_graph.nodes),
                        "edge_count": len(knowledge_graph.edges),
                        "profiled_table_count": len(profile_reports),
                    },
                    "interpretation": (
                        "Strict canonical value matching only. Findings apply to the bounded output "
                        "prefixes and candidate relationships inferred from profile metadata; skipped "
                        "relationships were not validated because both processed tables were unavailable."
                    ),
                })
        except Exception as exc:
            report.update({
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            errors.append(f"__cross_table_integrity__: {type(exc).__name__}: {exc}")

        report_path = audit_dir / "cross_table_integrity.json"
        report["report_path"] = str(report_path)
        _write_json(report_path, report)
        print(
            "[LANGGRAPH] cross-table integrity evaluation "
            f"status={report['status']} validated={report['validated_relationships']} "
            f"issues={report['issue_count']}",
            flush=True,
        )
        return {
            "cross_table_integrity": report,
            "cross_table_integrity_path": str(report_path),
            "errors": errors,
        }

    handlers = {
        "initialize": initialize,
        "profile_dataset": profile_dataset,
        "select_table": select_table,
        "profile_table": profile_table,
        "plan_table": plan_table,
        "validate_plan": validate_plan,
        "approve_plan": approve_plan,
        "execute_table": execute_table,
        "profile_after": profile_after,
        "evaluate_table": evaluate_table,
        "write_audit": write_audit,
        "evaluate_cross_table_integrity": evaluate_cross_table_integrity,
    }
    checkpoint_path = guidance_dir / "checkpoints" / f"{run_id}.sqlite"
    initial_state = {
        "run_id": run_id,
        "dataset_path": str(Path(output).resolve()),
        "output_dir": str(run_root.resolve()),
        "source_files": {name: str(Path(path).resolve()) for name, path in sorted(files.items())},
        "run_config": {
            "max_files": max_files,
            "profile_max_rows": int(config.PROFILE_MAX_ROWS),
            "preprocessing_max_rows": int(config.PREPROCESSING_MAX_ROWS),
            "max_table_iterations": max(1, int(config.PREPROCESSING_MAX_ITERATIONS)),
            "require_all_tables": bool(config.LLM_GUIDED_REQUIRE_ALL_TABLES),
        },
        "max_files": max_files,
        "max_plan_retries": 1,
        "max_correction_attempts": 0,
        "remaining_tables": sorted(files),
        "selected_tables": [],
        "selection_history": [],
        "completed_tables": [],
        "errors": [],
        "status": "running",
    }
    checkpoint_config = {"configurable": {"thread_id": run_id}}
    manifest_path = run_root / "run_manifest.json"
    manifest = {
        "run_id": run_id,
        "checkpoint_db": str(checkpoint_path),
        "source_files": initial_state["source_files"],
        "run_config": initial_state["run_config"],
        "status": "resumable" if resume_run_id else "running",
        "provider_event_log": str(provider_event_path),
        "provider_event_summary": str(provider_event_summary_path),
    }
    if not resume_run_id and checkpoint_path.exists():
        raise FileExistsError(f"Checkpoint already exists for run {run_id!r}; use resume_run_id to continue it.")
    _write_json(manifest_path, manifest)
    print(f"[LANGGRAPH] run_id={run_id}", flush=True)
    with open_sqlite_checkpointer(checkpoint_path) as checkpointer:
        graph = build_workflow_graph(handlers, checkpointer=checkpointer)
        graph_visualization = run_root / "workflow_graph.mmd"
        graph_visualization.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
        if resume_run_id:
            snapshot = graph.get_state(checkpoint_config)
            if not snapshot or not snapshot.values or not snapshot.next:
                raise ValueError(f"Run {run_id!r} has no interrupted workflow checkpoint to resume.")
            saved_sources = snapshot.values.get("source_files") or {}
            if saved_sources != initial_state["source_files"]:
                raise ValueError("Resume rejected: source file paths differ from the original run.")
            saved_config = snapshot.values.get("run_config") or {}
            if saved_config != initial_state["run_config"]:
                raise ValueError("Resume rejected: workflow limits/configuration differ from the original run.")
            if snapshot.values.get("status") in {"completed", "failed"}:
                raise ValueError(f"Run {run_id!r} is terminal and cannot be resumed.")
            final_state = graph.invoke(None, checkpoint_config)
        else:
            final_state = graph.invoke(initial_state, checkpoint_config)

    provider_event_summary = _summarize_provider_events(provider_event_path)
    _write_json(provider_event_summary_path, provider_event_summary)

    completed = final_state.get("completed_tables", [])
    results = {}
    for item in completed:
        table = item["table"]
        results[table] = item
    errors = {}
    for entry in final_state.get("errors", []):
        key, _, value = entry.partition(": ")
        errors[key] = value or entry
    readiness_summary = {}
    for item in results.values():
        readiness = item.get("readiness_status", "not_assessed")
        readiness_summary[readiness] = readiness_summary.get(readiness, 0) + 1
    report = {
        "workflow_version": "langgraph-iterative-preprocessing-1.1",
        "run_id": run_id,
        "run_directory": str(run_root),
        "max_files": max_files,
        "files_selected": len(final_state.get("selected_tables", [])),
        "schema_map": str(run_root / "global_schema_map.json"),
        "initial_profile_summaries": str(profile_dir / "initial_profile_summaries.json"),
        "source_row_scope": "first_20,000_rows",
        "profiling_row_limit": config.PROFILE_MAX_ROWS,
        "preprocessing_row_limit": config.PREPROCESSING_MAX_ROWS,
        "provider_preferences": {
            "table_selection": getattr(selector.provider, "preferred_provider", None),
            "preprocessing_plan": getattr(action_provider, "preferred_provider", None),
        },
        "provider_event_log": str(provider_event_path),
        "provider_event_summary": str(provider_event_summary_path),
        "provider_event_counts": provider_event_summary,
        "files": results,
        "cross_table_integrity": final_state.get("cross_table_integrity", {}),
        "cross_table_integrity_report": final_state.get("cross_table_integrity_path", ""),
        "errors": errors,
        "selection_order": (
            final_state.get("selected_tables", [])
            if final_state.get("selected_tables")
            else (["__table_selection__"] if "__table_selection__" in errors else [])
        ),
        "selection_history": final_state.get("selection_history", []),
        "status": "completed" if not errors else ("partial" if results else "failed"),
        "readiness_summary": readiness_summary,
        "stop_reason": final_state.get("stop_reason", ""),
        "remaining_files": final_state.get("remaining_tables", []),
        "checkpoint_db": str(checkpoint_path),
        "graph_nodes": list(handlers),
        "graph_visualization": str(graph_visualization),
        "note": (
            "LangGraph orchestrates dataset/table decisions and a bounded per-table LLM feedback loop: profile, plan, "
            "validate, execute, re-profile, evaluate, then ask the LLM to stop or propose the next incremental round. "
            "Each validated round is applied locally to chunks; no LLM calls occur in the chunk loop. Iterations are "
            "bounded by PREPROCESSING_MAX_ITERATIONS. Per-table planning and preprocessing use the independent "
            "PREPROCESSING_MAX_ROWS cap; all dataset profiling reads are limited to the first 20,000 source rows "  
            "and use the bounded source-order prefix rather than a full-file representative sample. " 
            "Original source files are never overwritten."
        ),
    }
    report_path = guidance_dir / "runs" / f"sequential_run_{run_id}.json"
    latest_path = guidance_dir / "sequential_run_report.json"
    report["run_report"] = str(report_path)
    report["latest_run_report"] = str(latest_path)
    from llm_guided.dataset_runner import _write_json
    _write_json(report_path, report)
    _write_json(latest_path, report)
    manifest["status"] = report["status"]
    manifest["run_report"] = str(report_path)
    _write_json(manifest_path, manifest)
    return report
