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


class DatasetProfilerEngine:
    """Coordinates profiling and embeds duplicate analysis in profile reports."""

    def __init__(self):
        self.dataset = DatasetProfiler()
        self.columns = ColumnProfiler()
        self.memory = MemoryProfiler()
        self.keys = KeyDetector()
        self.builder = ReportBuilder()
        self.writer = ReportWriter()
        self.fuzzy_duplicates = FuzzyDuplicateProfiler()

    def _attach_duplicate_analysis(
        self, dataset_profile, dataframe, column_profiles, scope
    ):
        fuzzy_profile = self.fuzzy_duplicates.profile(
            dataframe,
            column_profiles,
            scope=scope,
        )
        dataset_profile["duplicate_analysis"] = {
            "exact_duplicate_rows": int(dataset_profile.get("duplicate_rows", 0)),
            "exact_duplicate_percentage": float(
                dataset_profile.get("duplicate_percentage", 0.0)
            ),
            "fuzzy_value_matching": fuzzy_profile,
        }

    def profile(self, table_name, dataframe):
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
            dataset_profile,
            fuzzy_dataframe,
            column_profiles,
            scope=fuzzy_scope,
        )

        report = self.builder.build(
            dataset_profile,
            column_profiles,
            memory_profile,
            key_profile,
        )
        self.writer.save(table_name, report)
        return report

    def profile_chunks(
        self,
        table_name,
        chunks,
        sample_size: int | None = None,
        sample_seed: int = 42,
    ):
        """Stream profile stats and fuzzy duplicate candidates with bounded sampling.

        Exact duplicate counts remain disk-backed in DatasetProfiler. Fuzzy
        matching always uses at most MAX_ROWS_FOR_DETECTION rows, independently
        of the optional sample returned to the caller.

        Returns (report, sample_dataframe_or_None). The returned sample is
        created only when sample_size is provided. If requested, sample_size
        must be a positive integer; it is an explicit caller-controlled bound.
        """
        if sample_size is not None and int(sample_size) <= 0:
            raise ValueError("sample_size must be a positive integer or None")

        dataset_state = self.dataset.start_streaming(table_name)
        column_state = self.columns.start_streaming()
        memory_state = self.memory.start_streaming()
        key_state = self.keys.start_streaming()

        fuzzy_sample_size = max(1, int(config.MAX_ROWS_FOR_DETECTION))
        requested_sample_size = (
            int(sample_size) if sample_size is not None else 0
        )
        reservoir_size = max(fuzzy_sample_size, requested_sample_size)

        reservoir: list = []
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
                if reservoir
                else pd.DataFrame()
            )

            # Fuzzy profiling is independently capped. A larger explicitly
            # requested return sample must not increase fuzzy matching workload.
            if len(reservoir_dataframe) > fuzzy_sample_size:
                fuzzy_dataframe = reservoir_dataframe.sample(
                    n=fuzzy_sample_size,
                    random_state=sample_seed,
                ).reset_index(drop=True)
            else:
                fuzzy_dataframe = reservoir_dataframe

            fuzzy_scope = (
                "full_dataframe"
                if rows_seen <= fuzzy_sample_size
                else "bounded_sample"
            )
            self._attach_duplicate_analysis(
                dataset_profile,
                fuzzy_dataframe,
                column_profiles,
                scope=fuzzy_scope,
            )

            report = self.builder.build(
                dataset_profile,
                column_profiles,
                memory_profile,
                key_profile,
            )
            self.writer.save(table_name, report)

            returned_sample = None
            if sample_size is not None and not reservoir_dataframe.empty:
                returned_sample = reservoir_dataframe.iloc[
                    :requested_sample_size
                ].reset_index(drop=True)

            return report, returned_sample
        except Exception:
            # finalize_streaming normally cleans the SQLite duplicate store.
            # This covers failures before finalization as well.
            self.dataset._cleanup(dataset_state)
            raise

    @staticmethod
    def _update_reservoir(reservoir, rows_seen, chunk, size, rng):
        """Bounded, chunk-level reservoir approximation for profile samples."""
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

        # Chunk-level approximation to Algorithm R: the whole remainder of
        # this chunk receives its average inclusion probability. It avoids a
        # Python loop over every source row, but is not exact Algorithm R.
        inclusion_prob = size / max(rows_seen + remaining, 1)
        num_replacements = min(
            remaining,
            size,
            round(inclusion_prob * remaining),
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
