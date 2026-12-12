"""Chunked CSV entry point for the TrippinnI preprocessing planner.

The source CSV is never modified. Each chunk is independently profiled and
processed by the bounded runtime. Output columns are unioned across chunks.
Chunk-local statistics can differ, so review cross-chunk consistency.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import pandas as pd

import config
from llm_guided.providers import ProviderRouter
from preprocessing.runtime import run_dataframe



def count_csv_rows(input_path: str | Path, *, chunksize: int = 100_000) -> int:
    """Count data rows with bounded memory when an explicit full count is needed.

    The main profiling and preprocessing paths use fixed row caps and should
    not call this helper to establish a percentage-based prefix.
    """
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {source}")
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")
    total = 0
    for chunk in pd.read_csv(source, chunksize=chunksize, low_memory=False):
        total += len(chunk)
    return total


def run_csv_chunks(
    input_path: str | Path,
    *,
    output_dir: str | Path,
    chunksize: int = 50_000,
    provider=None,
    max_iterations: int = 5,
    allow_imputation: bool = False,
    max_rows: int | None = 5_000,
    context_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Process CSV chunks, then stream-align their output schemas."""
    source = Path(input_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {source}")
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive or None")
    if max_rows is None:
        raise ValueError("Unbounded preprocessing is disabled. Supply an explicit max_rows limit.")
    destination.mkdir(parents=True, exist_ok=True)
    chunk_root = destination / "chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)

    source_stem = source.name[:-7] if source.name.lower().endswith(".csv.gz") else source.stem
    output_path = destination / f"{source_stem}_processed.csv"
    temp_path = destination / f".{source_stem}_processed.tmp"
    index_path = destination / f"{source_stem}_chunk_report.json"
    if temp_path.exists():
        temp_path.unlink()

    # Reuse one router across chunks so Gemini/Groq pacing and failover state
    # are shared for the complete table run.
    provider = provider or ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER)
    chunk_reports: list[dict[str, Any]] = []
    chunk_paths: list[Path] = []
    output_columns: list[str] = []
    total_rows = 0
    print(
        f"[PREPROCESS] table={source.name} | row_limit={max_rows:,} "
        f"| chunk_size={chunksize:,} | provider_order="
        f"{','.join(getattr(p, 'name', 'unknown') for p in getattr(provider, 'providers', []))}",
        flush=True,
    )
    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(source, chunksize=chunksize, nrows=max_rows, low_memory=False), start=1
        ):
            chunk_name = f"{source.stem}_chunk_{chunk_number:06d}"
            print(
                f"[PREPROCESS] table={source.name} | chunk={chunk_number} "
                f"| rows={len(chunk):,} | starting",
                flush=True,
            )
            report = run_dataframe(
                chunk,
                file_name=chunk_name,
                output_dir=chunk_root / chunk_name,
                provider=provider,
                max_iterations=max_iterations,
                allow_imputation=allow_imputation,
                context_metadata=context_metadata,
            )
            processed_chunk = Path(report["output_file"])
            if not processed_chunk.is_file():
                raise RuntimeError(f"Chunk {chunk_number} did not produce an output CSV")
            # Only read headers here. Full chunk data is loaded one chunk at a time
            # during the final streaming pass.
            header = list(pd.read_csv(processed_chunk, nrows=0).columns)
            for column in header:
                if column not in output_columns:
                    output_columns.append(column)
            chunk_paths.append(processed_chunk)
            total_rows += len(chunk)
            # Keep only compact metadata in RAM. Full action histories and profiles
            # already live in each chunk's JSON report on disk.
            print(
                f"[PREPROCESS] table={source.name} | chunk={chunk_number} "
                f"| status={report.get('status')} "
                f"| committed_actions={report.get('committed_actions', 0)} "
                f"| rows_completed={total_rows:,}/{max_rows:,}",
                flush=True,
            )
            chunk_reports.append({
                "chunk": chunk_number,
                "rows": len(chunk),
                "run_id": report["run_id"],
                "action_count": len(report.get("actions", [])),
                "committed_actions": report.get("committed_actions", 0),
                "status": report.get("status", "unknown"),
                "stop_reason": report.get("stop_reason"),
                "output_columns": header,
                "chunk_report": report["report_file"],
            })
            del chunk, report, processed_chunk, header
            gc.collect()

        if not chunk_paths:
            pd.read_csv(source, nrows=0).to_csv(temp_path, index=False)
        else:
            for i, processed_chunk in enumerate(chunk_paths):
                output_chunk = pd.read_csv(processed_chunk, low_memory=False)
                output_chunk = output_chunk.reindex(columns=output_columns)
                output_chunk.to_csv(
                    temp_path,
                    mode="a" if i else "w",
                    header=(i == 0),
                    index=False,
                )
                del output_chunk
                gc.collect()
        temp_path.replace(output_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    chunk_statuses = [item.get("status", "unknown") for item in chunk_reports]
    failed_chunks = sum(status in {"failed", "partial", "unknown"} for status in chunk_statuses)
    successful_chunks = len(chunk_statuses) - failed_chunks
    table_status = "completed"
    if failed_chunks:
        table_status = "partial" if successful_chunks else "failed"
    schema_signatures = {tuple(item.get("output_columns", [])) for item in chunk_reports}
    summary = {
        "status": table_status,
        "failed_chunks": failed_chunks,
        "successful_chunks": successful_chunks,
        "chunk_schema_variation": len(schema_signatures) > 1,
        "chunk_schema_count": len(schema_signatures),
        "input_file": str(source.resolve()),
        "output_file": str(output_path.resolve()),
        "chunksize": chunksize,
        "max_rows": max_rows,
        "rows_limit_reached": total_rows >= max_rows,
        "scope": "bounded_prefix_only",
        "chunks_processed": len(chunk_reports),
        "rows_processed": total_rows,
        "output_columns": output_columns,
        "configured_providers": [getattr(p, "name", "unknown") for p in getattr(provider, "providers", [])],
        "preferred_provider": getattr(provider, "preferred_provider", None),
        "last_provider": getattr(provider, "last_provider", None),
        "last_model": getattr(provider, "last_model", None),
        "allow_imputation": allow_imputation,
        "chunk_reports": chunk_reports,
        "note": (
            "Each chunk is planned independently. Learned thresholds and action "
            "choices may vary between chunks; chunk schema variation is explicitly "
            "recorded and must be reviewed before downstream use. The final CSV "
            "uses a deterministic union schema, but a missing derived flag in a "
            "chunk means that action was not applied to that chunk."
        ),
    }
    index_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["summary_report"] = str(index_path.resolve())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked TrippinnI preprocessing runner")
    parser.add_argument("input_csv", help="Path to source CSV (source remains unchanged)")
    parser.add_argument("--output-dir", default="outputs/preprocessing")
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=5_000, help="Maximum prefix rows to process; unbounded scans are disabled")
    parser.add_argument(
        "--allow-imputation",
        action="store_true",
        help="Enable numeric median imputation for this run; review is required",
    )
    args = parser.parse_args()
    result = run_csv_chunks(
        args.input_csv,
        output_dir=args.output_dir,
        chunksize=args.chunksize,
        provider=ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER),
        max_iterations=args.max_iterations,
        allow_imputation=args.allow_imputation,
        max_rows=args.max_rows,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
