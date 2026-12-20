"""Dimension-aware quality scoring for the prototype."""

from __future__ import annotations

from collections import Counter
from typing import List

from models.issue import Issue


class QualityScore:
    """Compute bounded, dimension-specific quality scores.

    Issue counts are normalized against the appropriate denominator:
    missing cells against cells, duplicates against rows, and value/rule
    violations against rows. Penalties are capped so one noisy detector
    cannot produce a negative or otherwise invalid score.
    """

    WEIGHTS = {
        "missing": 0.25,
        "duplicate": 0.15,
        "datatype": 0.20,
        "outlier": 0.15,
        "conformance": 0.10,
        "temporal": 0.05,
        "plausibility": 0.05,
        "referential": 0.05,
        "bias": 0.03,
        "fairness": 0.03,
        "interoperability": 0.03,
        "drift": 0.03,
        "distribution_shift": 0.03,
        "robustness": 0.03,
    }

    def __init__(self, **weights: float) -> None:
        self.weights = dict(self.WEIGHTS)
        for name, value in weights.items():
            if name not in self.weights:
                raise ValueError(f"Unknown quality dimension: {name}")
            self.weights[name] = float(value)
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Quality weights must sum to a positive value")
        self.weights = {name: value / total for name, value in self.weights.items()}

    def calculate(
        self, issues: List[Issue], total_records: int, total_cells: int | None = None
    ) -> dict:
        counts = Counter(issue.issue_type.lower() for issue in issues)
        dimension_issue_types = {
            "datatype": {"datatype", "identifier_dtype_drift"},
            "conformance": {
                "conformance", "invalid_icd_code_format", "unsupported_icd_version",
                "code_leading_zero_loss", "protected_column_removed", "identifier_value_changed",
            },
            "temporal": {"temporal", "temporal_order_violation"},
            "plausibility": {"plausibility", "negative_length_of_stay"},
            "robustness": {"row_count_change", "column_removed"},
        }
        dimension_counts = {
            dimension: sum(
                1 for issue in issues
                if issue.issue_type.lower() in issue_types
            )
            for dimension, issue_types in dimension_issue_types.items()
        }

        # Missingness findings are column-level aggregates. Their metadata
        # carries the number of affected cells, which is the correct
        # denominator for completeness scoring.
        missing_affected = sum(
            int(
                issue.metadata.get("missing_cells", 0)
                or issue.metadata.get("newly_missing", 0)
                or 0
            )
            for issue in issues
            if issue.issue_type.lower() in {"missing", "missingness_regression"}
        )
        referential_affected = sum(
            max(
                int(issue.metadata.get("orphan_rows", 0) or 0),
                int(issue.metadata.get("duplicate_parent_keys", 0) or 0),
            )
            for issue in issues
            if issue.issue_type.lower() == "referential"
        )

        denominators = {
            "missing": max(int(total_cells or total_records), 1),
            "duplicate": max(int(total_records), 1),
            "datatype": max(int(total_cells or total_records), 1),
            "outlier": max(int(total_records), 1),
            "conformance": max(int(total_records), 1),
            "temporal": max(int(total_records), 1),
            "plausibility": max(int(total_records), 1),
            "referential": max(int(total_records), 1),
            # These are dataset-level assessment dimensions: one detected
            # warning should not disappear merely because the table is large.
            "bias": 1,
            "fairness": 1,
            "interoperability": 1,
            "drift": 1,
            "distribution_shift": 1,
            "robustness": 1,
        }

        category_scores = {}
        for name, weight in self.weights.items():
            count = (
                missing_affected
                if name == "missing"
                else referential_affected
                if name == "referential"
                else int(dimension_counts.get(name, counts.get(name, 0)))
            )
            denominator = denominators[name]
            error_rate = min(count / denominator, 1.0)
            category_scores[name] = {
                "count": count,
                "denominator": denominator,
                "error_rate": round(error_rate, 6),
                "score": round((1.0 - error_rate) * 100.0, 2),
                "weight": round(weight, 6),
            }

        overall = sum(item["score"] * item["weight"] for item in category_scores.values())
        return {
            "overall_score": round(overall, 2),
            "category_scores": category_scores,
            "grade": self._grade(overall),
        }

    @staticmethod
    def _grade(score: float) -> str:
        if score >= 95:
            return "Excellent"
        if score >= 85:
            return "Good"
        if score >= 70:
            return "Fair"
        if score >= 50:
            return "Poor"
        return "Critical"