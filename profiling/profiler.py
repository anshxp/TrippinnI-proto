from __future__ import annotations

import random

import pandas as pd

import config
from profiling.dataset_profiler import DatasetProfiler
from profiling.column_profiler import ColumnProfiler
from profiling.memory_profiler import MemoryProfiler
from profiling.key_detector import KeyDetector
from profiling.report_builder import ReportBuilder
from profiling.report_writer import ReportWriter
from profiling.fuzzy_duplicate_profiler import FuzzyDuplicateProfiler
from detectors.outlier_detector import OutlierDetector


class DatasetProfilerEngine:
    """Coordinates profiling, fuzzy duplicate analysis, and bounded outlier screening."""

    OUTLIER_SAMPLE_CAP = 5000
    OUTLIER_SAMPLE_SEED = 42

    def __init__(self, output_dir=None):
        self.dataset = DatasetProfiler()
        self.columns = ColumnProfiler()
        self.memory = MemoryProfiler()
        self.keys = KeyDetector()
        self.builder = ReportBuilder()
        self.writer = ReportWriter(output_dir=output_dir)
        self.fuzzy_duplicates = FuzzyDuplicateProfiler()
        self.outliers = OutlierDetector()

    def _attach_duplicate_analysis(self, dataset_profile, dataframe, column_profiles, scope):
        fuzzy_profile = self.fuzzy_duplicates.profile(
            dataframe, column_profiles, scope=scope
        )
        dataset_profile["duplicate_analysis"] = {
            "exact_duplicate_rows": int(dataset_profile.get("duplicate_rows", 0)),
            "exact_duplicate_percentage": float(
                dataset_profile.get("duplicate_percentage", 0.0)
            ),
            "fuzzy_value_matching": fuzzy_profile,
        }

    def profile(self, table_name, dataframe, relative_output_path=None):
        dataset_profile = self.dataset.profile(table_name, dataframe)
        column_profiles = self.columns.profile(dataframe)
        memory_profile = self.memory.profile(dataframe)
        key_profile = self.keys.detect(dataframe)

        fuzzy_sample_limit = max(1, int(config.MAX_ROWS_FOR_DETECTION))
        if len(dataframe) > fuzzy_sample_limit:
            fuzzy_dataframe = dataframe.sample(
                n=fuzzy_sample_limit,
                random_state=config.DETECTION_SAMPLE_SEED,
            )
            fuzzy_scope = "bounded_sample"
        else:
            fuzzy_dataframe = dataframe
            fuzzy_scope = "full_dataframe"

        self._attach_duplicate_analysis(
            dataset_profile, fuzzy_dataframe, column_profiles, scope=fuzzy_scope
        )
        report = self.builder.build(
            dataset_profile, column_profiles, memory_profile, key_profile
        )

        outlier_sample = self._bounded_sample(dataframe)
        self._attach_outlier_summary(table_name, report, outlier_sample)
        self.writer.save(table_name, report, relative_path=relative_output_path)
        return report

    def profile_chunks(
        self,
        table_name,
        chunks,
        sample_size: int | None = None,
        sample_seed: int = 42,
        relative_output_path=None,
    ):
        """Stream statistics/exact duplicates and run bounded analyses.

        Fuzzy matching and outlier screening use bounded samples, not full-table
        counts. Returns (report, requested_sample_or_None).
        """
        if sample_size is not None and int(sample_size) <= 0:
            raise ValueError("sample_size must be a positive integer or None")

        dataset_state = self.dataset.start_streaming(table_name)
        column_state = self.columns.start_streaming()
        memory_state = self.memory.start_streaming()
        key_state = self.keys.start_streaming()

        fuzzy_sample_size = max(1, int(config.MAX_ROWS_FOR_DETECTION))
        requested_sample_size = int(sample_size) if sample_size is not None else 0
        reservoir_size = max(fuzzy_sample_size, requested_sample_size)
        reservoir = []
        rows_seen = 0
        rng = random.Random(sample_seed)

        try:
            for chunk in chunks:
                self.dataset.update_streaming(dataset_state, chunk)
                self.columns.update_streaming(column_state, chunk)
                self.memory.update_streaming(memory_state, chunk)
                self.keys.update_streaming(key_state, chunk)
                rows_seen = self._update_reservoir(
                    reservoir, rows_seen, chunk, reservoir_size, rng
                )

            dataset_profile = self.dataset.finalize_streaming(dataset_state)
            column_profiles = self.columns.finalize_streaming(column_state)
            memory_profile = self.memory.finalize_streaming(memory_state)
            key_profile = self.keys.finalize_streaming(key_state)

            reservoir_dataframe = (
                pd.DataFrame(reservoir).reset_index(drop=True)
                if reservoir else pd.DataFrame()
            )

            if len(reservoir_dataframe) > fuzzy_sample_size:
                fuzzy_dataframe = reservoir_dataframe.sample(
                    n=fuzzy_sample_size, random_state=sample_seed
                ).reset_index(drop=True)
            else:
                fuzzy_dataframe = reservoir_dataframe

            fuzzy_scope = (
                "full_dataframe" if rows_seen <= fuzzy_sample_size
                else "bounded_sample"
            )
            self._attach_duplicate_analysis(
                dataset_profile, fuzzy_dataframe, column_profiles, scope=fuzzy_scope
            )

            report = self.builder.build(
                dataset_profile, column_profiles, memory_profile, key_profile
            )

            # Outlier sample is independently bounded from fuzzy matching.
            outlier_sample = self._bounded_sample(reservoir_dataframe)
            self._attach_outlier_summary(table_name, report, outlier_sample)

            self.writer.save(table_name, report, relative_path=relative_output_path)

            returned_sample = None
            if sample_size is not None and not reservoir_dataframe.empty:
                returned_sample = reservoir_dataframe.iloc[
                    :requested_sample_size
                ].reset_index(drop=True)
            return report, returned_sample

        except Exception:
            self.dataset._cleanup(dataset_state)
            raise

    def _bounded_sample(self, dataframe):
        if dataframe is None or dataframe.empty:
            return dataframe
        if len(dataframe) <= self.OUTLIER_SAMPLE_CAP:
            return dataframe
        return dataframe.sample(
            n=self.OUTLIER_SAMPLE_CAP,
            random_state=self.OUTLIER_SAMPLE_SEED,
        )

    def _attach_outlier_summary(self, table_name, profile_report, sample):
        """Embed flag-only outlier summaries into profiling JSON."""
        configured_methods = [
            "iqr_1.5", "modified_z_mad_3.5", "isolation_forest", "lof"
        ]
        if sample is None or sample.empty:
            profile_report["outlier_detection"] = {
                "status": "not_applicable",
                "reason": "No detection sample available",
                "sample_rows": 0,
                "configured_methods": configured_methods,
                "active_methods": [],
                "eligible_features": [],
                "excluded_features": {},
                "numeric_features": 0,
                "flagged_rows_by_method": {},
                "method_issue_counts": {},
                "rows_flagged_by_at_least_two_methods": 0,
                "rows_flagged_by_at_least_three_methods": 0,
                "rows_flagged_by_all_methods": 0,
            }
            return

        try:
            detection = self.outliers.detect({table_name: sample}, profile_report)
            stats = detection.statistics.get(table_name, {})
            profile_report["outlier_detection"] = {
                "status": stats.get("status", "completed"),
                "sample_rows": int(len(sample)),
                "sample_scope": "bounded profile sample; not full-table outlier counts",
                "configured_methods": stats.get("methods", configured_methods),
                "active_methods": stats.get("active_methods", []),
                "eligible_features": stats.get("eligible_features", []),
                "excluded_features": stats.get("excluded_features", {}),
                "numeric_features": int(stats.get("numeric_features", 0)),
                "flagged_rows_by_method": stats.get("flagged_rows_by_method", {}),
                "method_issue_counts": stats.get("method_issue_counts", {}),
                "rows_flagged_by_at_least_two_methods": int(
                    stats.get("rows_flagged_by_at_least_two_methods", 0)
                ),
                "rows_flagged_by_at_least_three_methods": int(
                    stats.get("rows_flagged_by_at_least_three_methods", 0)
                ),
                "rows_flagged_by_all_methods": int(
                    stats.get("rows_flagged_by_all_methods", 0)
                ),
                "reason": stats.get("reason"),
            }
        except Exception as exc:
            profile_report["outlier_detection"] = {
                "status": "failed",
                "sample_rows": int(len(sample)),
                "error": str(exc),
            }

    @staticmethod
    def _update_reservoir(reservoir, rows_seen, chunk, size, rng):
        """Bounded, chunk-level reservoir sampling approximation."""
        if size <= 0:
            raise ValueError("reservoir size must be positive")

        if len(reservoir) < size:
            needed = size - len(reservoir)
            take = min(needed, len(chunk))
            reservoir.extend(row for _, row in chunk.iloc[:take].iterrows())
            rows_seen += take
            chunk = chunk.iloc[take:]

        remaining = len(chunk)
        if remaining == 0:
            return rows_seen

        # Chunk-level approximation; not exact Algorithm R.
        inclusion_prob = size / max(rows_seen + remaining, 1)
        num_replacements = min(
            remaining, size, round(inclusion_prob * remaining)
        )
        if num_replacements > 0:
            selected = chunk.sample(
                n=num_replacements,
                random_state=rng.randint(0, 2**31 - 1),
            )
            slots = rng.sample(range(size), num_replacements)
            for slot, (_, row) in zip(slots, selected.iterrows()):
                reservoir[slot] = row

        rows_seen += remaining
        return rows_seen
