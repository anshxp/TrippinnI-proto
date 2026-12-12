""""Opt-in bounded runner for one DataFrame or chunk."""
from __future__ import annotations
import json, time, uuid, traceback
from pathlib import Path
import pandas as pd
import config
from llm_guided.providers import ProviderRouter
from preprocessing.agent import HostedLLMPlanner
from preprocessing.registry import build_action_registry, profile_dataframe, validate_action_parameters


def run_dataframe(df: pd.DataFrame, *, file_name: str, output_dir: str | Path, provider=None, max_iterations: int = 5, allow_imputation: bool = False, context_metadata: dict | None = None) -> dict:
    """Profile -> LLM selects one registered tool -> execute -> re-profile.

    Pass a bounded chunk/table. This function does not read whole source files.
    """
    if max_iterations < 1: raise ValueError("max_iterations must be positive")
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    safe_name=Path(file_name).stem.replace(" ","_")
    archive=root/"archive"; archive.mkdir(parents=True,exist_ok=True)
    specs,handlers=build_action_registry()
    if not allow_imputation: specs=[s for s in specs if s.name!="median_imputation"]
    spec_map={s.name:s for s in specs}
    planner=HostedLLMPlanner(provider=provider or ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER))
    working=df.copy(deep=True)
    profile=profile_dataframe(working)
    history=[]; reports=[]; run_id=uuid.uuid4().hex
    committed_signatures = set()
    stopped_by_planner = False
    stop_reason = None
    run_status = "completed"
    for iteration in range(1, max_iterations + 1):
        print(
            f"[PREPROCESS] file={file_name} | iteration={iteration}/{max_iterations} "
            f"| rows={len(working):,} | columns={len(working.columns):,} | requesting planner",
            flush=True,
        )
        decision = None
        normalized_parameters = None
        validation_feedback = None
        # Retry invalid planner parameters once, before executing anything.
        for plan_attempt in range(2):
            try:
                decision = planner.choose_action(
                    profile,
                    specs,
                    history,
                    context_metadata=context_metadata,
                    validation_feedback=validation_feedback,
                )
            except Exception as exc:
                reports.append({
                    "iteration": iteration,
                    "action": None,
                    "status": "planner_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "before_profile": profile,
                })
                history.append({"iteration": iteration, "action": None, "status": "planner_failed"})
                run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                stop_reason = "planner_failed"
                break

            name = decision.get("action")
            print(
                f"[PREPROCESS] file={file_name} | iteration={iteration} "
                f"| planner proposed action={name!r} | stop={decision.get('stop', False)}",
                flush=True,
            )
            if not isinstance(name, str):
                validation_feedback = "The action field must be a string. Choose one exact registered action name or stop."
                if plan_attempt == 1:
                    reports.append({"iteration": iteration, "action": None, "status": "invalid_decision", "error": validation_feedback, "before_profile": profile, "planner_attempts": 2})
                    history.append({"iteration": iteration, "action": None, "status": "invalid_decision", "error": validation_feedback})
                    run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                    stop_reason = "invalid_decision"
                continue
            if decision.get("stop") is True or name == "stop":
                stopped_by_planner = True
                stop_reason = "planner_stop"
                reports.append({"iteration": iteration, "action": "stop", "status": "planner_stopped", "rationale": str(decision.get("rationale", "")), "before_profile": profile})
                history.append({"iteration": iteration, "action": "stop", "status": "planner_stopped", "rationale": str(decision.get("rationale", ""))})
                break
            if name not in spec_map:
                reports.append({
                    "iteration": iteration,
                    "action": name,
                    "status": "unregistered_action_blocked",
                    "error": f"LLM selected unregistered action: {name!r}; no action was executed.",
                    "allowed_actions": sorted(spec_map),
                    "before_profile": profile,
                })
                history.append({"iteration": iteration, "action": name, "status": "unregistered_action_blocked"})
                run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                stop_reason = "unregistered_action"
                break
            parameters = decision.get("parameters", {})
            if not isinstance(parameters, dict):
                validation_feedback = "parameters must be a JSON object. Return a JSON object matching the selected action parameter_schema."
                if plan_attempt == 1:
                    reports.append({"iteration": iteration, "action": name, "status": "invalid_parameters", "error": validation_feedback, "before_profile": profile, "planner_attempts": 2})
                    history.append({"iteration": iteration, "action": name, "status": "invalid_parameters", "error": validation_feedback})
                    run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                    stop_reason = "invalid_parameters"
            try:
                normalized_parameters = validate_action_parameters(working, name, parameters)
                break
            except (TypeError, ValueError) as exc:
                validation_feedback = (
                    f"Your previous parameters for action {name!r} were rejected: {exc}. "
                    f"Available columns and dtypes: "
                    + json.dumps(profile.get("columns", {}), ensure_ascii=False, default=str)
                    + ". Return corrected parameters for one registered action, or stop."
                )
                reports.append({
                    "iteration": iteration,
                    "action": name,
                    "status": "validation_rejected",
                    "parameters": parameters,
                    "error": str(exc),
                    "planner_attempt": plan_attempt + 1,
                    "before_profile": profile,
                })
                history.append({
                    "iteration": iteration,
                    "action": name,
                    "parameters": parameters,
                    "status": "validation_rejected",
                    "error": str(exc),
                })
                if plan_attempt == 1:
                    reports.append({
                        "iteration": iteration,
                        "action": name,
                        "status": "invalid_parameters",
                        "parameters": parameters,
                        "error": str(exc),
                        "before_profile": profile,
                        "planner_attempts": plan_attempt + 1,
                    })
                    history.append({
                        "iteration": iteration,
                        "action": name,
                        "status": "invalid_parameters",
                        "error": str(exc),
                    })
                    run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                    stop_reason = "invalid_parameters"
        if stopped_by_planner or stop_reason in {"planner_failed", "unregistered_action", "invalid_parameters"}:
            break
        if decision is None or normalized_parameters is None:
            run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
            stop_reason = stop_reason or "invalid_plan"
            break

        spec = spec_map[name]
        if spec.requires_approval:
            reports.append({
                "iteration": iteration,
                "action": name,
                "module": spec.module,
                "status": "approval_required",
                "rationale": str(decision.get("rationale", "")),
                "error": "Action was not executed because explicit human approval is required.",
                "before_profile": profile,
                "requires_approval": True,
            })
            history.append({"iteration": iteration, "action": name, "status": "approval_required"})
            run_status = "partial"
            stop_reason = "approval_required"
            break

        signature = json.dumps(
            {"action": name, "parameters": normalized_parameters},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if signature in committed_signatures:
            reports.append({
                "iteration": iteration,
                "action": name,
                "parameters": normalized_parameters,
                "status": "repeated_action_blocked",
                "error": "The exact action and parameter combination was already committed; the planner may select a different column set or action on the next iteration.",
                "before_profile": profile,
            })
            history.append({
                "iteration": iteration,
                "action": name,
                "parameters": normalized_parameters,
                "status": "repeated_action_blocked",
            })
            # Do not execute the duplicate. Continue the bounded outer loop so
            # the planner can choose another parameterization or stop.
            continue

        started = time.time()
        action_id = uuid.uuid4().hex
        before = profile
        try:
            print(
                f"[PREPROCESS] file={file_name} | iteration={iteration} "
                f"| executing action={name!r}",
                flush=True,
            )
            result = handlers[name](
                working,
                parameters=normalized_parameters,
                archive_dir=archive,
                run_id=run_id,
                action_id=action_id,
            )
            if not isinstance(result, dict) or result.get("status") != "committed":
                error = result.get("error", "Action handler did not commit.") if isinstance(result, dict) else "Invalid action handler result."
                reports.append({
                    "iteration": iteration,
                    "action": name,
                    "parameters": normalized_parameters,
                    "status": "failed",
                    "error": str(error),
                    "before_profile": before,
                })
                history.append({"iteration": iteration, "action": name, "status": "failed", "error": str(error)})
                run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
                stop_reason = "action_failed"
                break

            working = result.get("dataset", working)
            profile = profile_dataframe(working)
            record = {
                "run_id": run_id,
                "action_id": action_id,
                "iteration": iteration,
                "planner_attempts": plan_attempt + 1,
                "action": name,
                "module": spec.module,
                "status": "committed",
                "rationale": str(decision.get("rationale", "")),
                "parameters": normalized_parameters,
                "summary": result.get("summary", ""),
                "changed_records": result.get("changed_records", 0),
                "archived_records": result.get("archived_records", 0),
                "details": result.get("details", {}),
                "before_profile": before,
                "after_profile": profile,
                "elapsed_seconds": round(time.time() - started, 3),
            }
            reports.append(record)
            history.append({
                "iteration": iteration,
                "action": name,
                "parameters": normalized_parameters,
                "module": spec.module,
                "status": "committed",
                "summary": record["summary"],
            })
            committed_signatures.add(signature)
            print(
                f"[PREPROCESS] file={file_name} | iteration={iteration} "
                f"| action={name!r} committed | changed_records={record['changed_records']:,} "
                f"| elapsed={record['elapsed_seconds']:.2f}s",
                flush=True,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            reports.append({
                "iteration": iteration,
                "action": name,
                "parameters": normalized_parameters,
                "status": "failed",
                "error": error,
                "traceback": traceback.format_exc(),
                "before_profile": before,
            })
            history.append({"iteration": iteration, "action": name, "status": "failed", "error": error})
            run_status = "partial" if any(x.get("status") == "committed" for x in reports) else "failed"
            stop_reason = "action_exception"
            break

    if run_status == "completed" and not stopped_by_planner and stop_reason is None and iteration == max_iterations:
        stop_reason = "max_iterations_reached"
    output_path=root/f"{safe_name}_processed.csv"; tmp=output_path.with_suffix(".tmp")
    working.to_csv(tmp,index=False); tmp.replace(output_path)
    action_log_path = archive / f"{run_id}_action_log.jsonl"
    with action_log_path.open("w", encoding="utf-8") as stream:
        for item in reports:
            stream.write(json.dumps({"run_id": run_id, **item}, default=str) + "\n")
    report_path=root/f"{safe_name}_preprocessing_report.json"
    provider_instances = getattr(planner.provider, "providers", [])
    if not isinstance(provider_instances, (list, tuple)):
        provider_instances = []
    report={"run_id":run_id,"file_name":file_name,"iterations":len({item.get("iteration") for item in reports}),"action_events":len(reports),"status":run_status,"stop_reason":stop_reason,"provider":getattr(planner.provider, "last_provider", None),"model":getattr(planner.provider, "last_model", None),"configured_providers":[getattr(p, "name", "unknown") for p in provider_instances],"preferred_provider":getattr(planner.provider, "preferred_provider", None),"planner_failures":sum(1 for item in reports if str(item.get("status","")).startswith("planner") or item.get("status") in {"unregistered_action_blocked", "invalid_parameters", "invalid_decision"}),"validation_rejections":sum(1 for item in reports if item.get("status")=="validation_rejected"),"context_metadata_tables": list((context_metadata or {}).get("tables", {}).keys()),"final_profile":profile,"actions":reports,"committed_actions":sum(1 for item in reports if item.get("status")=="committed"),"action_log":str(action_log_path),"output_file":str(output_path),"archive_dir":str(archive)}
    report_path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    report["report_file"]=str(report_path)
    return report
