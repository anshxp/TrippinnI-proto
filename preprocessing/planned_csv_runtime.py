"""Chunked CSV execution using one prevalidated table-level plan (no LLM calls)."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.plan_executor import execute_plan_on_dataframe


def run_csv_with_plan(
    input_path: str | Path,
    *,
    plan: dict[str, Any],
    output_dir: str | Path,
    chunksize: int,
    max_rows: int,
    archive_dir: str | Path,
    run_id: str,
    approved: bool = False,
) -> dict[str, Any]:
    source = Path(input_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {source}")
    if chunksize <= 0 or max_rows <= 0:
        raise ValueError("chunksize and max_rows must be positive; unbounded execution is disabled.")
    destination.mkdir(parents=True, exist_ok=True)
    archive = Path(archive_dir)
    archive.mkdir(parents=True, exist_ok=True)
    stem = source.name[:-7] if source.name.lower().endswith(".csv.gz") else source.stem
    output_path = destination / f"{stem}_processed.csv"
    temporary = destination / f".{stem}_processed.tmp"
    report_path = destination / f"{stem}_planned_execution_report.json"
    action_log_path = archive / f"{run_id}_planned_action_log.jsonl"
    if temporary.exists():
        temporary.unlink()

    chunks = []
    rows_processed = 0
    committed_actions = 0
    failed_chunks = 0
    chunk_number = 0
    try:
        for chunk_number, frame in enumerate(
            pd.read_csv(source, chunksize=chunksize, nrows=max_rows, low_memory=False), start=1
        ):
            print(
                f"[LANGGRAPH EXECUTION] table={source.name} chunk={chunk_number} "
                f"rows={len(frame):,} applying {len(plan.get('actions', []))} planned action(s)",
                flush=True,
            )
            processed, result = execute_plan_on_dataframe(
                frame, plan, archive_dir=archive, run_id=run_id, chunk_number=chunk_number, approved=approved
            )
            if result["status"] != "completed":
                failed_chunks += 1
            committed_actions += int(result.get("committed_actions", 0))
            rows_processed += len(frame)
            processed.to_csv(
                temporary,
                mode="a" if chunk_number > 1 else "w",
                header=chunk_number == 1,
                index=False,
            )
            for event in result.get("actions", []):
                with action_log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"run_id": run_id, "table": source.name, "chunk": chunk_number, **event}, ensure_ascii=False, default=str) + "\\n")
            chunks.append({
                "chunk": chunk_number,
                "rows": len(frame),
                "status": result["status"],
                "actions": result.get("actions", []),
                "error": result.get("error"),
            })
            del frame, processed, result
            gc.collect()
        if chunk_number == 0:
            pd.read_csv(source, nrows=0).to_csv(temporary, index=False)
        temporary.replace(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    status = "completed" if failed_chunks == 0 else ("partial" if failed_chunks < chunk_number else "failed")
    report = {
        "status": status,
        "run_id": run_id,
        "input_file": str(source.resolve()),
        "output_file": str(output_path.resolve()),
        "row_limit": max_rows,
        "chunksize": chunksize,
        "rows_processed": rows_processed,
        "chunks_processed": chunk_number,
        "failed_chunks": failed_chunks,
        "committed_action_executions": committed_actions,
        "plan_action_count": len(plan.get("actions", [])),
        "plan_execution_mode": "one_validated_table_plan_reused_for_every_chunk",
        "llm_calls_during_chunk_execution": 0,
        "action_log": str(action_log_path),
        "chunks": chunks,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report["summary_report"] = str(report_path.resolve())
    return report
