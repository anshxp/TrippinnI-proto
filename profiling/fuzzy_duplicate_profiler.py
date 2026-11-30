"""Approximate duplicate-value profiling for text-like, non-identifier columns.

This profiler reports fuzzy value pairs as candidates only. Similar values in one
column do not establish that two records are duplicates.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

import config


class FuzzyDuplicateProfiler:
    """Bounded fuzzy matching of unique text values, embedded in profile reports."""

    def __init__(self) -> None:
        self.enabled = bool(config.FUZZY_DUPLICATE_ENABLED)
        self.threshold = float(config.FUZZY_DUPLICATE_THRESHOLD)
        self.min_length = int(config.FUZZY_DUPLICATE_MIN_LENGTH)
        self.max_values = max(1, int(config.FUZZY_DUPLICATE_MAX_VALUES_PER_COLUMN))
        self.max_matches_per_value = max(
            1, int(config.FUZZY_DUPLICATE_MAX_MATCHES_PER_VALUE)
        )
        self.max_reported_pairs_per_column = 100

    @staticmethod
    def _normalize(value: Any) -> str:
        if pd.isna(value):
            return ""
        return " ".join(str(value).strip().casefold().split())

    @staticmethod
    def _is_identifier(column: str, metadata: dict) -> bool:
        semantic_type = str(metadata.get("semantic_type", "")).lower()
        name = str(column).lower()
        return (
            semantic_type in {"identifier", "id", "key"}
            or name.endswith("_id")
            or name in {"subject_id", "hadm_id", "stay_id", "event_id", "row_id"}
        )

    def profile(
        self,
        dataframe: pd.DataFrame,
        column_profiles: dict[str, dict] | None = None,
        *,
        scope: str = "full_dataframe",
    ) -> dict:
        column_profiles = column_profiles or {}
        eligible_columns: list[str] = []
        results_by_column: dict[str, dict] = {}
        total_candidate_pairs = 0

        if not self.enabled:
            return {
                "enabled": False,
                "method": "RapidFuzz ratio over unique normalized text values",
                "scope": scope,
                "rows_in_scope": int(len(dataframe)),
                "threshold": self.threshold,
                "minimum_value_length": self.min_length,
                "columns_checked": [],
                "columns": {},
                "candidate_pair_count": 0,
                "note": "Fuzzy duplicate profiling is disabled by configuration.",
            }

        for column in dataframe.columns:
            series = dataframe[column]
            if not (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                continue

            metadata = column_profiles.get(column, {})
            if self._is_identifier(column, metadata):
                continue

            normalized_values = series.map(self._normalize)
            frequencies = Counter(
                value for value in normalized_values
                if value and len(value) >= self.min_length
            )
            # Prefer common values when the per-column unique-value cap applies.
            unique_values = sorted(
                frequencies,
                key=lambda value: (-frequencies[value], value),
            )
            if len(unique_values) < 2:
                continue

            eligible_columns.append(column)
            capped_values = unique_values[: self.max_values]
            capped = len(unique_values) > len(capped_values)
            pairs: dict[tuple[str, str], float] = {}

            for value in capped_values:
                extracted = process.extract(
                    value,
                    capped_values,
                    scorer=fuzz.ratio,
                    score_cutoff=self.threshold,
                    limit=self.max_matches_per_value + 1,
                )
                for matched_value, score, _ in extracted:
                    if matched_value == value:
                        continue
                    left, right = sorted((value, matched_value))
                    if left == right:
                        continue
                    if (left, right) not in pairs or score > pairs[(left, right)]:
                        pairs[(left, right)] = float(score)

            ordered_pairs = sorted(
                pairs.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
            total_candidate_pairs += len(ordered_pairs)
            reported_pairs = [
                {
                    "value_a": left,
                    "value_b": right,
                    "similarity_score": round(score, 2),
                    "frequency_a_in_scope": int(frequencies[left]),
                    "frequency_b_in_scope": int(frequencies[right]),
                }
                for (left, right), score in ordered_pairs[
                    : self.max_reported_pairs_per_column
                ]
            ]

            results_by_column[column] = {
                "unique_values_considered": len(capped_values),
                "unique_values_total": len(unique_values),
                "unique_value_cap_applied": capped,
                "candidate_pair_count": len(ordered_pairs),
                "reported_pair_count": len(reported_pairs),
                "candidate_pairs": reported_pairs,
            }

        return {
            "enabled": True,
            "method": "RapidFuzz ratio over unique normalized text values",
            "scope": scope,
            "rows_in_scope": int(len(dataframe)),
            "threshold": self.threshold,
            "minimum_value_length": self.min_length,
            "maximum_unique_values_per_column": self.max_values,
            "maximum_matches_per_value": self.max_matches_per_value,
            "maximum_reported_pairs_per_column": self.max_reported_pairs_per_column,
            "columns_checked": eligible_columns,
            "columns": results_by_column,
            "candidate_pair_count": int(total_candidate_pairs),
            "note": (
                "Fuzzy value pairs are review candidates, not confirmed duplicate "
                "records. Row-level similarity is not inferred from a single-column "
                "value match."
            ),
        }
