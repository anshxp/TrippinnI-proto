"""Chunked CSV execution using one prevalidated table-level plan (no LLM calls)."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.plan_executor import execute_plan_on_dataframe
from preprocessing.csv_io import code_column_dtypes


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
    chunk_root = destination / "chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)
    for stale_chunk in chunk_root.glob(f"{stem}_{run_id}_chunk_*.csv"):
        stale_chunk.unlink()
    if temporary.exists():
        temporary.unlink()
    # This path is owned by this run/iteration. Remove a stale artifact left by
    # an interrupted attempt so it cannot be mistaken for the current result.
    if output_path.exists():
        output_path.unlink()
    if action_log_path.exists():
        action_log_path.unlink()

    chunks: list[dict[str, Any]] = []
    chunk_paths: list[Path] = []
    output_columns: list[str] = []
    rows_processed = 0
    committed_actions = 0
    failed_chunks = 0
    chunk_number = 0
    source_dtypes = code_column_dtypes(source)
    try:
        for chunk_number, frame in enumerate(
            pd.read_csv(
                source, chunksize=chunksize, nrows=max_rows,
                low_memory=False, dtype=source_dtypes,
            ),
            start=1,
        ):
            print(
                f"[LANGGRAPH EXECUTION] table={source.name} chunk={chunk_number} "
                f"rows={len(frame):,} applying {len(plan.get('actions', []))} planned action(s)",
                flush=True,
            )
            processed, result = execute_plan_on_dataframe(
                frame,
                plan,
                archive_dir=archive,
                run_id=run_id,
                chunk_number=chunk_number,
                approved=approved,
            )
            if result["status"] != "completed":
                failed_chunks += 1
            committed_actions += int(result.get("committed_actions", 0))
            rows_processed += len(frame)
            chunk_path = chunk_root / f"{stem}_{run_id}_chunk_{chunk_number:06d}.csv"
            processed.to_csv(chunk_path, index=False)
            chunk_paths.append(chunk_path)
            header = list(processed.columns)
            for column in header:
                if column not in output_columns:
                    output_columns.append(column)
            for event in result.get("actions", []):
                with action_log_path.open("a", encoding="utf-8") as log:
                    log.write(
                        json.dumps(
                            {"run_id": run_id, "table": source.name, "chunk": chunk_number, **event},
                            ensure_ascii=False,
                            default=str,
                        ) + "\n"
                    )
            chunks.append({
                "chunk": chunk_number,
                "rows": len(frame),
                "chunk_file": str(chunk_path.resolve()),
                "status": result["status"],
                "output_columns": header,
                "actions": result.get("actions", []),
                "error": result.get("error"),
            })
            del frame, processed, result
            gc.collect()

        completed_chunks = chunk_number - failed_chunks
        status = (
            "completed" if failed_chunks == 0
            else ("partial" if completed_chunks > 0 else "failed")
        )

        # Publish a consolidated CSV only when every chunk completed. Failed
        # chunks remain under chunks/ for diagnosis, but no mixed-success
        # dataset is exposed as a processed output.
        if status == "completed":
            if not chunk_paths:
                pd.read_csv(source, nrows=0).to_csv(temporary, index=False)
            else:
                for index, chunk_path in enumerate(chunk_paths):
                    output_chunk = pd.read_csv(
                        chunk_path, low_memory=False,
                        dtype=code_column_dtypes(chunk_path),
                    )
                    output_chunk = output_chunk.reindex(columns=output_columns)
                    output_chunk.to_csv(
                        temporary,
                        mode="a" if index else "w",
                        header=index == 0,
                        index=False,
                    )
                    del output_chunk
                    gc.collect()
            temporary.replace(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    schema_signatures = {tuple(item.get("output_columns", [])) for item in chunks}
    report = {
        "status": status,
        "run_id": run_id,
        "input_file": str(source.resolve()),
        "output_file": str(output_path.resolve()) if status == "completed" else None,
        "output_published": status == "completed",
        "diagnostic_chunk_directory": str(chunk_root.resolve()),
        "completed_chunks": chunk_number - failed_chunks,
        "row_limit": max_rows,
        "chunksize": chunksize,
        "rows_processed": rows_processed,
        "chunks_processed": chunk_number,
        "failed_chunks": failed_chunks,
        "committed_action_executions": committed_actions,
        "plan_action_count": len(plan.get("actions", [])),
        "plan_execution_mode": "one_validated_table_plan_reused_for_every_chunk",
        "llm_calls_during_chunk_execution": 0,
        "chunk_schema_variation": len(schema_signatures) > 1,
        "output_columns": output_columns,
        "action_log": str(action_log_path),
        "chunks": chunks,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report["summary_report"] = str(report_path.resolve())
    return report
