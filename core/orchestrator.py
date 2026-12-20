"""
orchestrator.py

Coordinates all TrippinnI modules.
"""

import gc
import json
import time
from pathlib import Path

import psutil
import pandas as pd

import config
from core.loader import LoaderManager
from preprocessing.csv_runtime import count_csv_rows, run_csv_chunks
from llm_guided.providers import ProviderRouter
from core.memory_utils import downcast_dataframe, release
from profiling.profiler import DatasetProfilerEngine
from quality.detector import QualityDetector
from quality.confidence import ConfidenceAggregator
from context.semantic_context import SemanticContextBuilder
from context.knowledge_graph import KnowledgeGraphBuilder
from context.context_engine import ContextEngine
from detectors.cross_table_integrity_detector import CrossTableIntegrityDetector


def select_llm_guided_source_files(
    catalog_tables: dict[str, Path],
    requested_tables: tuple[str, ...] | list[str],
    max_files: int,
) -> dict[str, Path]:
    """Return the exact configured LangGraph input set, failing closed on mistakes."""
    if not requested_tables:
        return dict(catalog_tables)
    requested = list(requested_tables)
    if len(requested) != len(set(requested)):
        raise ValueError("TRIPPINNI_LLM_GUIDED_TABLES contains duplicate table names.")
    missing = sorted(set(requested) - set(catalog_tables))
    if missing:
        raise ValueError(
            "Configured LLM-guided table(s) are missing from the loader catalog: "
            + ", ".join(missing)
        )
    if len(requested) > max_files:
        raise ValueError(
            "TRIPPINNI_LLM_GUIDED_MAX_FILES must be at least the number of "
            "TRIPPINNI_LLM_GUIDED_TABLES entries."
        )
    return {name: catalog_tables[name] for name in requested}


class Orchestrator:

    def __init__(self):

        self.loader_manager = LoaderManager()

        self.profiler = DatasetProfilerEngine()

        self.quality_detector = QualityDetector()
        self.confidence = ConfidenceAggregator()

        self.profiles = {}
        self.quality_results = {}
        self.semantic_context = {}
        self.knowledge_graph = None
        self.detection_samples = {}

        # Persistent table-level checkpoint. A table is marked complete only
        # after profiling AND quality detection finish successfully.
        self.checkpoint_path = config.OUTPUT_ROOT / "reports" / "profiling" / ".checkpoint.json"
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        # For visibility while running on constrained hardware - see
        # _log_memory below. Not used for any decision-making, purely
        # so you can watch RSS stay bounded across a real 10GB run
        # instead of taking it on faith.
        self._process = psutil.Process()
        # Version 6 invalidates checkpoints created under the old 10% profile scope.
        self._checkpoint_version = 6

    ##################################################################

    def initialize(
        self,
        dataset_type,
        dataset_path
    ):

        self.loader_manager.initialize(
            dataset_type,
            dataset_path
        )

        print("Dataset initialized.")

        self._process_tables()

    ##################################################################

    def _process_tables(self):

        self.profiles = {}
        self.quality_results = {}
        self.semantic_context = {}
        self.knowledge_graph = None
        self.detection_samples = {}

        loader = self.loader_manager.get_loader()
        tables = loader.get_tables()
        total_tables = len(tables)
        completed_tables = self._load_checkpoint()

        # Resume must restore persisted summaries as well as the checkpoint;
        # otherwise a fully completed run appears empty to downstream callers.
        if completed_tables:
            self._load_persisted_results(completed_tables)
            print()
            print(f"RESUME: skipping {len(completed_tables):,} completed table(s)")

        print()
        print("=" * 78)
        print(f"PROFILING STARTED | {total_tables} table(s)")
        print("=" * 78)

        for table_index, table in enumerate(tables, start=1):

            if table in completed_tables:
                print(f"[{table_index}/{total_tables}] SKIP: {table} (already completed)")
                continue

            if hasattr(loader, "get_dataframe_chunks"):
                # Profile and detect quality issues only within the deterministic
                # first PROFILE_MAX_ROWS source rows.
                source_path = self._get_source_path(loader, table)
                file_size_mb = source_path.stat().st_size / (1024 ** 2)
                profile_row_limit = config.PROFILE_MAX_ROWS

                print()
                print("-" * 78)
                print(
                    f"[{table_index}/{total_tables}] "
                    f"PROFILING: {source_path.name}"
                )
                print(f"  Source: {source_path}")
                print(f"  File size: {file_size_mb:,.1f} MB")
                print(f"  Profiling scope: first {profile_row_limit:,} source rows (or all rows if shorter)")
                print(f"  Chunk size: {config.CSV_CHUNK_SIZE:,} rows")
                print("  Stage: bounded first-20k streaming + profiling")

                chunks = loader.get_dataframe_chunks(
                    table,
                    chunksize=config.CSV_CHUNK_SIZE,
                    max_rows=profile_row_limit,
                )
                progress_chunks = self._progress_chunks(
                    chunks,
                    table=table,
                    filename=source_path.name,
                    total_rows=0,
                    table_index=table_index,
                    total_tables=total_tables,
                )

                profile_started = time.monotonic()
                report, sample = self.profiler.profile_chunks(
                    table,
                    progress_chunks,
                    sample_size=config.PROFILE_MAX_ROWS,
                    sample_seed=config.DETECTION_SAMPLE_SEED,
                )
                sampling_details = (report.get("dataset") or {}).get("sampling")
                if isinstance(sampling_details, dict):
                    sampling_details.update({
                        "source_scope": (
                            f"first_{profile_row_limit}_source_rows_or_all_if_shorter"
                        ),
                        "representative_sample": False,
                    })
                profile_elapsed = time.monotonic() - profile_started
                self.profiles[table] = report

                print(
                    f"  Stage complete: profiling | "
                    f"elapsed {self._format_duration(profile_elapsed)}"
                )

                if sample is not None:
                    print(
                        f"  Stage: quality detection | "
                        f"sample rows: {len(sample):,}"
                    )
                    sample = downcast_dataframe(sample)

                    detection_started = time.monotonic()
                    if config.RETAIN_DETECTION_SAMPLES:
                        self.detection_samples[table] = sample.copy()
                    result = self.quality_detector.run(
                        {table: sample},
                        report,
                    )
                    result.issues = self.confidence.aggregate(result.issues)
                    local_context = SemanticContextBuilder().build({table: report})
                    local_graph = KnowledgeGraphBuilder().build(local_context)
                    result.issues = ContextEngine().enrich_issues(result.issues, local_graph)
                    self.quality_results[table] = result
                    self._save_quality_result(table, result)
                    detection_elapsed = time.monotonic() - detection_started

                    print(
                        f"  Stage complete: quality detection | "
                        f"elapsed {self._format_duration(detection_elapsed)} | "
                        f"issues: {result.total_issues}"
                    )

                    release(sample)

                print("  Stage: saving report + releasing table resources")
                loader.clear_cache()
                gc.collect()
                self._log_memory(table)
                self._mark_table_complete(table)
                completed_tables.add(table)
                print(f"  Checkpoint saved: {table}")
                continue

            # Fallback for any loader without chunked reading support
            # (e.g. a future JSON/FHIR loader). Full-load, then downcast
            # and subsample before detection, same as the chunked path
            # achieves via streaming.
            print()
            print("-" * 78)
            print(
                f"[{table_index}/{total_tables}] "
                f"PROFILING: {table} (non-chunked loader)"
            )
            print("  Stage: loading full table into memory")
            profile_started = time.monotonic()
            dataframe = loader.get_dataframe(table)
            # Keep the non-chunked path consistent with the fixed source-order
            # prefix used by the streaming path.
            dataframe = dataframe.head(config.PROFILE_MAX_ROWS).copy()
            dataframe = downcast_dataframe(dataframe)

            self.profiles[table] = self.profiler.profile(
                table,
                dataframe,
            )
            profile_elapsed = time.monotonic() - profile_started
            print(
                f"  Stage complete: profiling | "
                f"rows: {len(dataframe):,} | "
                f"elapsed {self._format_duration(profile_elapsed)}"
            )

            # Quality detection receives the same first-N prefix used for
            # profiling. MAX_ROWS_FOR_DETECTION remains an internal bound for
            # expensive fuzzy matching, not a second row-selection policy.
            detection_frame = dataframe

            print(
                f"  Stage: quality detection | "
                f"sample rows: {len(detection_frame):,}"
            )
            if config.RETAIN_DETECTION_SAMPLES:
                self.detection_samples[table] = detection_frame.copy()
            result = self.quality_detector.run(
                {table: detection_frame},
                self.profiles[table],
            )

            result.issues = self.confidence.aggregate(result.issues)
            local_context = SemanticContextBuilder().build({table: self.profiles[table]})
            local_graph = KnowledgeGraphBuilder().build(local_context)
            result.issues = ContextEngine().enrich_issues(result.issues, local_graph)

            self.quality_results[table] = result
            self._save_quality_result(table, result)

            release(dataframe, detection_frame)
            loader.clear_cache()
            self._log_memory(table)
            self._mark_table_complete(table)
            completed_tables.add(table)
            print(f"  Checkpoint saved: {table}")
        
        self._build_context_layer()

        # Sequential LLM-guided workflow: build the global schema map once,
        # let the hosted LLM select one table, preprocess it, re-profile the
        # result, then use that evidence for the next table selection.
        if config.LLM_GUIDED_ENABLED:
            try:
                from llm_guided.dataset_runner import run_dataset_llm_guidance

                catalog = getattr(loader, "catalog", None)
                source_files = (
                    {name: path for name, path in catalog.tables.items()}
                    if catalog is not None else {}
                )
                source_files = select_llm_guided_source_files(
                    source_files,
                    config.LLM_GUIDED_TABLES,
                    config.LLM_GUIDED_MAX_FILES,
                )
                if config.LLM_GUIDED_TABLES:
                    print("LLM-guided strict table allowlist: " + ", ".join(source_files))
                if not source_files:
                    print("LLM-guided preprocessing skipped: loader exposes no source-file catalog.")
                else:
                    print()
                    print("=" * 78)
                    print("SEQUENTIAL LLM-GUIDED PREPROCESSING")
                    llm_result = run_dataset_llm_guidance(
                        files=source_files,
                        output_dir=config.OUTPUT_ROOT / "llm_guided",
                        profile_reports=self.profiles,
                        max_files=config.LLM_GUIDED_MAX_FILES,
                    )
                    print(f"Global schema map: {llm_result['schema_map']}")
                    print(f"Files selected: {llm_result['files_selected']} / {llm_result['max_files']}")
                    print(f"Selection order: {', '.join(llm_result['selection_order']) or 'none'}")
                    for file_name, paths in llm_result["files"].items():
                        print(f"  {file_name}: {paths['status']}")
                        print(f"    processed={paths['processed_file']}")
                        print(f"    post-profile={paths['after_profile']}")
                    for file_name, error in llm_result.get("errors", {}).items():
                        print(f"  {file_name}: preprocessing failed: {error}")
                    print(f"Sequential run report: {llm_result['run_report']}")
            except Exception as exc:
                print(f"Sequential LLM-guided preprocessing FAILED: {type(exc).__name__}: {exc}")

        print()
        print("=" * 78)
        print("Dataset profiling, semantic context, and quality detection completed.")
        print("=" * 78)

    def _run_preprocessing_if_enabled(self, table: str, source_path: Path, *, loader=None) -> None:
        """Run opt-in preprocessing after profiling without modifying source data."""
        if not config.PREPROCESSING_ENABLED:
            return
        source_path = Path(source_path)
        if not source_path.is_file() or "".join(source_path.suffixes[-2:]).lower() not in {".csv", ".csv.gz"}:
            print(f"  Preprocessing skipped for {table}: source is not a supported CSV file")
            return

        output_dir = config.OUTPUT_ROOT / "preprocessing" / table
        source_stem = source_path.name[:-7] if source_path.name.lower().endswith(".csv.gz") else source_path.stem
        expected_output = output_dir / f"{source_stem}_processed.csv"
        expected_report = output_dir / f"{source_stem}_chunk_report.json"
        if expected_output.is_file() and expected_report.is_file():
            print(f"  Preprocessing already exists for {table}: {expected_output}")
            return

        # Preprocessing has its own fixed cap. Do not scan the full source to
        # calculate a percentage-based prefix; the chunk reader stops at max_rows.
        max_rows = config.PREPROCESSING_MAX_ROWS
        context_metadata = self._preprocessing_context_metadata(table)
        print(
            f"  Stage: LLM-guided preprocessing | source: {source_path.name} | "
            f"maximum rows: first {max_rows:,} (or all rows if the file is shorter)"
        )
        try:
            summary = run_csv_chunks(
                source_path,
                output_dir=output_dir,
                chunksize=config.PREPROCESSING_CHUNK_SIZE,
                provider=ProviderRouter(preferred_provider=config.PREPROCESSING_PROVIDER),
                max_iterations=config.PREPROCESSING_MAX_ITERATIONS,
                allow_imputation=config.PREPROCESSING_ALLOW_IMPUTATION,
                max_rows=max_rows,
                context_metadata=context_metadata,
            )
        except Exception as exc:
            print(f"  Preprocessing FAILED for {table}: {type(exc).__name__}: {exc}")
            return

        print(
            f"  Preprocessing complete for {table}: "
            f"{summary['rows_processed']:,} rows across "
            f"{summary['chunks_processed']:,} chunks"
        )
        print(f"  Preprocessed output: {summary['output_file']}")
        print(f"  Preprocessing report: {summary['summary_report']}")

    def _preprocessing_table_order(self, available_tables: list[str]) -> list[str]:
        """Select seed tables and optionally traverse their metadata-linked component.

        'all' or '*' selects every discovered table. Otherwise the configured
        table names are seeds. When connected-table traversal is enabled, a
        breadth-first traversal follows only shared-identifier candidate edges
        already inferred by the semantic context layer.
        """
        available = set(available_tables)
        configured = {name.strip() for name in config.PREPROCESSING_TABLES}
        if not configured:
            return []
        if configured & {"all", "*"}:
            seeds = set(available)
        else:
            seeds = configured & available
            missing = sorted(configured - available)
            if missing:
                print(f"  Warning: preprocessing seed table(s) not found: {', '.join(missing)}")
        if not seeds:
            return []

        adjacency: dict[str, set[str]] = {name: set() for name in available}
        if config.PREPROCESSING_INCLUDE_CONNECTED_TABLES and self.knowledge_graph is not None:
            graph = self.knowledge_graph.to_dict()
            for edge in graph.get("edges", []):
                if edge.get("relation") != "SHARED_IDENTIFIER_CANDIDATE":
                    continue
                endpoint_tables = set()
                for endpoint in (edge.get("source", ""), edge.get("target", "")):
                    if endpoint.startswith("column:") and "." in endpoint:
                        name = endpoint[len("column:"):].rsplit(".", 1)[0]
                        if name in available:
                            endpoint_tables.add(name)
                for name in endpoint_tables:
                    adjacency[name].update(endpoint_tables - {name})

        # Stable BFS order preserves reproducibility and makes linked files
        # adjacent in the run sequence. A selected seed's connected component
        # is processed once, even when several seeds overlap.
        order: list[str] = []
        seen: set[str] = set()
        queue = sorted(seeds)
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            if config.PREPROCESSING_INCLUDE_CONNECTED_TABLES:
                queue.extend(sorted(adjacency.get(current, set()) - seen))
        return order

    def _preprocessing_context_metadata(self, target_table: str) -> dict:
        """Return compact metadata for this table and directly linked tables only."""
        all_tables = self.semantic_context.get("tables", {})
        linked_tables = {target_table}
        candidate_edges = []
        if self.knowledge_graph is not None:
            graph = self.knowledge_graph.to_dict()
            for edge in graph.get("edges", []):
                if edge.get("relation") != "SHARED_IDENTIFIER_CANDIDATE":
                    continue
                endpoints = [edge.get("source", ""), edge.get("target", "")]
                endpoint_tables = set()
                for endpoint in endpoints:
                    if endpoint.startswith("column:") and "." in endpoint:
                        endpoint_tables.add(endpoint[len("column:"):].rsplit(".", 1)[0])
                if target_table in endpoint_tables:
                    linked_tables.update(endpoint_tables)
                    candidate_edges.append(edge)

        # Keep the prompt focused on the current table and directly linked tables.
        selected_tables = {
            name: all_tables[name]
            for name in linked_tables
            if name in all_tables
        }
        context = {
            "context_version": self.semantic_context.get("context_version", "unknown"),
            "scope": "metadata_only_cross_table_context",
            "target_table": target_table,
            "tables": selected_tables,
            "candidate_relationships": candidate_edges,
        }
        return context

    def _build_context_layer(self) -> None:
        """Build and persist the dataset-level semantic/knowledge context."""
        if not self.profiles:
            return
        semantic_builder = SemanticContextBuilder()
        graph_builder = KnowledgeGraphBuilder()
        context_engine = ContextEngine()

        self.semantic_context = semantic_builder.build(self.profiles)
        self.knowledge_graph = graph_builder.build(self.semantic_context)
        cross_table = context_engine.detect_cross_table_structure(
            self.semantic_context,
            self.knowledge_graph,
        )

        integrity_detector = CrossTableIntegrityDetector()
        cross_table_integrity = integrity_detector.detect(
            self.detection_samples,
            self.knowledge_graph,
        )

        for issue in cross_table_integrity.issues:
            table_result = self.quality_results.get(issue.table)
            if table_result is None:
                continue
            table_result.issues.append(issue)
            from models.detector_result import DetectorResult
            table_result.detector_results.append(
                DetectorResult(
                    detector_name=integrity_detector.name,
                    issues=[issue],
                    statistics={},
                )
            )
            profile = self.profiles.get(issue.table, {})
            sample = self.detection_samples.get(issue.table)
            sample_rows = len(sample) if sample is not None else int(
                table_result.summary.get("evaluation", {}).get("sample_rows", 0)
            )
            sample_cells = (
                int(sample.size)
                if sample is not None
                else sample_rows * max(len(profile.get("columns", {})), 1)
            )
            rescored = self.quality_detector.scorer.calculate(
                table_result.issues,
                total_records=sample_rows,
                total_cells=sample_cells,
            )
            table_result.quality_score = rescored["overall_score"]
            table_result.summary = rescored
            if sample_rows:
                table_result.summary["evaluation"] = {
                    "sample_rows": sample_rows,
                    "profile_rows": int(
                        profile.get("dataset", {}).get("rows", sample_rows)
                    ),
                    "sample_fraction_of_profile": round(
                        sample_rows / max(
                            int(profile.get("dataset", {}).get("rows", sample_rows)),
                            1,
                        ),
                        6,
                    ),
                    "scope": "bounded detection sample; profiling may cover a larger prefix",
                }
            self._save_quality_result(issue.table, table_result)

        # Cross-table validation no longer needs the bounded samples after the
        # dataset-level report has been produced.
        self.detection_samples = {}

        output_dir = config.OUTPUT_ROOT / "reports" / "context"
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "semantic_context": self.semantic_context,
            "knowledge_graph": self.knowledge_graph.to_dict(),
            "cross_table_structure": cross_table.to_dict(),
            "cross_table_integrity": cross_table_integrity.to_dict(),
            "scope": "dataset_agnostic_healthcare",
            "note": "Cross-table integrity is validated against bounded synchronized detection samples. Findings quantify observed orphan values and parent-key uniqueness within that validation scope; they are not full-table guarantees.",
        }
        path = output_dir / "healthcare_context.json"
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, default=str)
            temporary.replace(path)
        except OSError as exc:
            print(f"  Warning: could not save healthcare context: {exc}")

        print(
            f"  Healthcare context: {len(self.knowledge_graph.nodes):,} graph nodes | "
            f"{len(self.knowledge_graph.edges):,} graph edges | "
            f"{cross_table.issue_count:,} relationship candidates | "
            f"{cross_table_integrity.issue_count:,} referential findings"
        )

    ##################################################################

    def _load_persisted_results(self, tables: set[str]) -> None:
        """Restore persisted profile and quality summaries on checkpoint resume."""
        profiling_dir = config.OUTPUT_ROOT / "reports" / "profiling"
        quality_dir = config.OUTPUT_ROOT / "reports" / "quality"

        from models.detector_result import DetectorResult
        from models.issue import Issue
        from models.quality_result import QualityResult

        for table in tables:
            profile_path = profiling_dir / f"{table}_profile.json"
            if profile_path.exists():
                try:
                    with profile_path.open("r", encoding="utf-8") as handle:
                        self.profiles[table] = json.load(handle)
                except (OSError, ValueError, TypeError) as exc:
                    print(f"  Warning: could not restore profile for {table}: {exc}")

            quality_path = quality_dir / f"{table}.json"
            if not quality_path.exists():
                continue
            try:
                with quality_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)

                restored_issues = [
                    Issue(
                        table=item.get("table", table),
                        row_index=int(item.get("row_index", 0)),
                        column=item.get("column"),
                        issue_type=item.get("issue_type", "unknown"),
                        severity=item.get("severity", "LOW"),
                        detector=item.get("detector", "unknown"),
                        original_value=item.get("original_value"),
                        expected_value=item.get("expected_value"),
                        confidence=float(item.get("confidence", 1.0)),
                        metadata=item.get("metadata") or {},
                    )
                    for item in payload.get("issues", [])
                ]

                restored_detectors = []
                for item in payload.get("detectors", []):
                    detector_issues = [
                        issue for issue in restored_issues
                        if issue.detector == item.get("detector")
                    ]
                    restored_detectors.append(
                        DetectorResult(
                            detector_name=item.get("detector", "unknown"),
                            issues=detector_issues,
                            statistics=item.get("statistics") or {},
                            execution_time=float(item.get("execution_time", 0.0)),
                            success=bool(item.get("success", True)),
                            error=item.get("error"),
                        )
                    )

                self.quality_results[table] = QualityResult(
                    detector_results=restored_detectors,
                    issues=restored_issues,
                    quality_score=float(payload.get("quality_score", 0.0)),
                    summary=payload.get("summary") or {},
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"  Warning: could not restore quality result for {table}: {exc}")

    ##################################################################

    def _save_quality_result(self, table: str, result) -> None:
        """Persist one table-level Module 2 result immediately after detection."""
        output_dir = config.OUTPUT_ROOT / "reports" / "quality"
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = table.replace("/", "_").replace("\\", "_")
        path = output_dir / f"{safe_name}.json"
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(result.to_dict(), handle, indent=2, default=str)
            temporary.replace(path)
        except OSError as exc:
            print(f"  Warning: could not save quality result for {table}: {exc}")

    ##################################################################
    def _load_checkpoint(self) -> set[str]:
        """Load table names that completed the full pipeline previously."""
        if not self.checkpoint_path.exists():
            return set()
        try:
            with self.checkpoint_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("version") != self._checkpoint_version:
                print(
                    "  Checkpoint version changed; restarting profiling "
                    "with the current prefix policy."
                )
                return set()
            return set(data.get("completed_tables", []))
        except (OSError, ValueError, TypeError):
            print("  Warning: checkpoint could not be read; starting without resume state.")
            return set()

    def _mark_table_complete(self, table: str) -> None:
        """Persist completion immediately after a table finishes successfully."""
        completed = self._load_checkpoint()
        completed.add(table)
        payload = {
            "version": self._checkpoint_version,
            "completed_tables": sorted(completed),
        }
        temporary = self.checkpoint_path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            temporary.replace(self.checkpoint_path)
        except OSError as exc:
            print(f"  Warning: could not save checkpoint: {exc}")

    ##################################################################

    @staticmethod
    def _get_source_path(loader, table: str) -> Path:
        """Return the actual source file for a catalog-backed table."""
        catalog = getattr(loader, "catalog", None)
        if catalog is None:
            return Path(table)
        return Path(catalog.get_table_path(table))

    ##################################################################

    @staticmethod
    def _get_mimic_row_count(table: str) -> int:
        """Compatibility shim; row counts must be loader- or source-derived.

        The legacy method name is retained for internal callers, but it no
        longer contains dataset-specific table mappings. Callers fall back to
        a generic loader row-count method or report the count as unavailable.
        """
        return 0

    ##################################################################

    def _progress_chunks(
        self,
        chunks,
        *,
        table: str,
        filename: str,
        total_rows: int,
        table_index: int,
        total_tables: int,
    ):
        """Yield profiling chunks while printing live progress and ETA."""
        started = time.monotonic()
        rows_seen = 0
        chunk_number = 0

        for chunk in chunks:
            chunk_number += 1
            rows_seen += len(chunk)

            elapsed = max(time.monotonic() - started, 1e-9)
            rate = rows_seen / elapsed

            if total_rows > 0:
                percent = min(rows_seen / total_rows * 100.0, 100.0)
                remaining = max(total_rows - rows_seen, 0)
                eta_seconds = remaining / rate if rate > 0 else 0
                progress = (
                    f"{percent:6.2f}% | "
                    f"{rows_seen:,}/{total_rows:,} rows | "
                    f"~{remaining:,} left | "
                    f"ETA {self._format_duration(eta_seconds)}"
                )
            else:
                progress = (
                    f"{rows_seen:,} rows | "
                    f"ETA unavailable"
                )

            print(
                f"  [{table_index}/{total_tables}] "
                f"{filename} | chunk {chunk_number} | "
                f"{progress} | "
                f"{rate:,.0f} rows/s | "
                f"elapsed {self._format_duration(elapsed)}"
            )
            yield chunk

        elapsed = time.monotonic() - started
        print(
            f"  [{table_index}/{total_tables}] {filename} | "
            f"READ COMPLETE | {rows_seen:,} rows | "
            f"{chunk_number} chunks | "
            f"elapsed {self._format_duration(elapsed)}"
        )

    ##################################################################

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(float(seconds), 0.0)
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, remaining = divmod(int(seconds), 60)
        if minutes < 60:
            return f"{minutes}m {remaining:02d}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"

    ##################################################################

    def _log_memory(self, table: str) -> None:
        """
        Print current process RSS after a table finishes. This is the
        thing to actually watch during a real 10GB run: if this number
        climbs steadily table over table instead of staying roughly flat,
        something is holding a reference it shouldn't.
        """

        rss_mb = self._process.memory_info().rss / (1024 ** 2)
        print(f"  [{table}] done - process RSS: {rss_mb:.1f} MB")

    ##################################################################

    def get_tables(self):

        return self.loader_manager.get_tables()

    ##################################################################

    def get_dataframe(
        self,
        table
    ):

        return self.loader_manager.get_dataframe(table)

    ##################################################################

    def get_schema(self):

        return self.loader_manager.get_schema()

    ##################################################################

    def get_profiles(self):

        return self.profiles

    ##################################################################

    def get_profile(
        self,
        table
    ):

        return self.profiles.get(table)

    ##################################################################

    def get_quality_results(self):

        return self.quality_results

    ##################################################################

    def get_quality_result(
        self,
        table
    ):

        return self.quality_results.get(table)