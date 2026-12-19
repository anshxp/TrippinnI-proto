"""Deterministic before/after integrity evaluation for preprocessing outputs.

This module is deliberately observational: it reports integrity regressions and
does not modify, impute, delete, or coerce values in either input DataFrame.

Row-level comparisons assume that source and processed frames represent the
same records in the same order. For chunked workflows, callers should evaluate
the same bounded prefix and preserve row order.
"""
from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from models.detector_result import DetectorResult
from models.issue import Issue


class PreprocessingIntegrityEvaluator:
    """Compare source and processed tables for high-impact integrity regressions."""

    NAME = "PreprocessingIntegrityEvaluator"

    TEMPORAL_PAIRS = (
        ("admittime", "dischtime"),
        ("intime", "outtime"),
        ("starttime", "endtime"),
        ("start_time", "end_time"),
        ("start_date", "end_date"),
        ("event_start", "event_end"),
    )

    def evaluate(
        self,
        source: pd.DataFrame,
        processed: pd.DataFrame,
        *,
        table: str = "dataset",
        identifier_columns: Iterable[str] | None = None,
        code_columns: Iterable[str] | None = None,
    ) -> DetectorResult:
        """Return structured findings for changes between two table versions."""
        result = DetectorResult(detector_name=self.NAME)
        if not isinstance(source, pd.DataFrame) or not isinstance(processed, pd.DataFrame):
            result.success = False
            result.error = "source and processed must both be pandas DataFrames"
            return result

        source_rows, processed_rows = len(source), len(processed)
        result.statistics.update({
            "table": table,
            "source_rows": source_rows,
            "processed_rows": processed_rows,
            "source_columns": len(source.columns),
            "processed_columns": len(processed.columns),
            "row_order_assumption": "same records in same order",
        })

        if source_rows != processed_rows:
            self._issue(
                result, table, "row_count_change", "HIGH",
                original=source_rows, expected=source_rows,
                metadata={
                    "processed_rows": processed_rows,
                    "delta": processed_rows - source_rows,
                    "requires_plan_review": True,
                    "note": "A row-count change may be intentional (for example, approved deduplication); verify against the validated plan.",
                },
            )

        source_columns, processed_columns = set(source.columns), set(processed.columns)
        removed = sorted(source_columns - processed_columns)
        added = sorted(processed_columns - source_columns)
        result.statistics["removed_columns"] = removed
        result.statistics["added_columns"] = added
        for column in removed:
            name = str(column).casefold()
            protected_identifier = self._looks_like_identifier(name)
            protected_code = self._looks_like_code(name)
            protected_temporal = (
                any(token in name for token in ("time", "date", "datetime"))
                or name in {"dob", "dod"}
            )
            if protected_identifier or protected_code or protected_temporal:
                severity = "CRITICAL" if protected_identifier or protected_code else "HIGH"
                self._issue(
                    result, table, "protected_column_removed", severity, column=column,
                    original=column, expected="protected identifier/code/temporal field retained",
                    metadata={
                        "source_column_removed": True,
                        "protected_identifier": protected_identifier,
                        "protected_code": protected_code,
                        "protected_temporal": protected_temporal,
                    },
                )
            else:
                self._issue(
                    result, table, "column_removed", "LOW", column=column,
                    original=column, expected="review against validated preprocessing plan",
                    metadata={
                        "source_column_removed": True,
                        "requires_plan_review": True,
                    },
                )

        if source_rows != processed_rows:
            result.statistics["row_level_comparison"] = {
                "performed": False,
                "reason": "Row counts differ; positional alignment cannot be assumed.",
            }
            result.statistics["identifier_integrity"] = {}
            result.statistics["code_integrity"] = {}
            result.statistics["missingness_comparison"] = {}
            result.statistics["temporal_ordering"] = {}
            result.statistics["flag_effectiveness"] = self._check_flag_effectiveness(
                processed, table, result
            )
            result.statistics["issue_count"] = result.issue_count
            result.statistics["status"] = "integrity_regressions_detected"
            return result

        result.statistics["row_level_comparison"] = {"performed": True}
        comparable_rows = source_rows
        common = [column for column in source.columns if column in processed.columns]
        result.statistics["common_columns"] = len(common)

        inferred_ids = set(identifier_columns or ())
        inferred_codes = set(code_columns or ())
        if identifier_columns is None:
            inferred_ids = {c for c in common if self._looks_like_identifier(str(c))}
        if code_columns is None:
            inferred_codes = {c for c in common if self._looks_like_code(str(c))}

        identifier_stats = {}
        for column in sorted(inferred_ids.intersection(common)):
            before = source[column].iloc[:comparable_rows]
            after = processed[column].iloc[:comparable_rows]
            mismatch = self._different_positions(before, after)
            dtype_changed = str(source[column].dtype) != str(processed[column].dtype)
            identifier_stats[column] = {
                "mismatched_values": mismatch,
                "source_dtype": str(source[column].dtype),
                "processed_dtype": str(processed[column].dtype),
                "dtype_changed": dtype_changed,
            }
            if mismatch:
                self._issue(
                    result, table, "identifier_value_changed", "CRITICAL", column,
                    original=mismatch, expected=0,
                    metadata={"identifier": True, "mismatched_rows": mismatch},
                )
            elif dtype_changed:
                self._issue(
                    result, table, "identifier_dtype_drift", "MEDIUM", column,
                    original=str(processed[column].dtype),
                    expected=str(source[column].dtype),
                    metadata={"identifier": True, **identifier_stats[column]},
                )
        result.statistics["identifier_integrity"] = identifier_stats

        code_stats = {}
        for column in sorted(inferred_codes.intersection(common)):
            before = source[column].iloc[:comparable_rows]
            after = processed[column].iloc[:comparable_rows]
            leading_zero_losses = self._leading_zero_losses(before, after)
            code_stats[column] = {"leading_zero_losses": leading_zero_losses}
            if leading_zero_losses:
                self._issue(
                    result, table, "code_leading_zero_loss", "CRITICAL", column,
                    original=leading_zero_losses, expected=0,
                    metadata={
                        "code_identifier": True,
                        "affected_rows": leading_zero_losses,
                        "note": "Code values are identifiers/categories; leading zeros are significant.",
                    },
                )
        result.statistics["code_integrity"] = code_stats

        missingness = {}
        for column in common:
            before = source[column].iloc[:comparable_rows]
            after = processed[column].iloc[:comparable_rows]
            before_missing = int(before.isna().sum())
            after_missing = int(after.isna().sum())
            introduced = int((after.isna() & ~before.isna()).sum())
            resolved = int((before.isna() & ~after.isna()).sum())
            missingness[column] = {
                "source_missing": before_missing,
                "processed_missing": after_missing,
                "newly_missing": introduced,
                "resolved_missing": resolved,
                "net_missing_change": after_missing - before_missing,
            }
            if introduced:
                self._issue(
                    result, table, "missingness_regression", "HIGH", column,
                    original=before_missing, expected=before_missing,
                    metadata={
                        "processed_missing": after_missing,
                        "newly_missing": introduced,
                        "resolved_missing": resolved,
                        "net_missing_change": after_missing - before_missing,
                        "comparison_rows": comparable_rows,
                    },
                )
        result.statistics["missingness_comparison"] = missingness

        temporal = self._check_temporal_pairs(source, processed, common, table, result)
        result.statistics["temporal_ordering"] = temporal
        flag_stats = self._check_flag_effectiveness(processed, table, result)
        result.statistics["flag_effectiveness"] = flag_stats
        result.statistics["issue_count"] = result.issue_count
        result.statistics["status"] = "integrity_regressions_detected" if result.issues else "no_regressions_detected"
        return result

    @staticmethod
    def _looks_like_identifier(name: str) -> bool:
        token = name.casefold()
        return token == "id" or token.endswith("_id") or token in {
            "subjectid", "hadmid", "stayid", "transferid", "row_id",
        }

    @staticmethod
    def _looks_like_code(name: str) -> bool:
        token = name.casefold()
        return token == "code" or token.endswith("_code") or token in {
            "icd", "icd_code", "icd10_code", "icd9_code",
        }

    @staticmethod
    def _different_positions(before: pd.Series, after: pd.Series) -> int:
        left = before.reset_index(drop=True)
        right = after.reset_index(drop=True)
        left_missing, right_missing = left.isna(), right.isna()
        both_missing = left_missing & right_missing
        equal_values = [
            PreprocessingIntegrityEvaluator._scalar_values_equal(a, b)
            for a, b in zip(left.tolist(), right.tolist())
        ]
        equal = pd.Series(equal_values, dtype=bool) | both_missing.reset_index(drop=True)
        return int((~equal).sum())

    @staticmethod
    def _scalar_values_equal(left: Any, right: Any) -> bool:
        if pd.isna(left) and pd.isna(right):
            return True
        if pd.isna(left) or pd.isna(right):
            return False
        if left == right:
            return True
        # Treat lexical and numeric representations as equivalent only when
        # the lexical form has no significant leading zeros.
        left_text, right_text = str(left).strip(), str(right).strip()
        if (
            (left_text.isdigit() and len(left_text) > 1 and left_text.startswith("0"))
            or (right_text.isdigit() and len(right_text) > 1 and right_text.startswith("0"))
        ):
            return False
        for lexical, other in ((left_text, right), (right_text, left)):
            if lexical.isdigit() and (len(lexical) == 1 or not lexical.startswith("0")):
                try:
                    if float(lexical).is_integer() and float(lexical) == float(other):
                        return True
                except (TypeError, ValueError, OverflowError):
                    pass
        return False

    @staticmethod
    def _leading_zero_losses(before: pd.Series, after: pd.Series) -> int:
        losses = 0
        for original, current in zip(before.tolist(), after.tolist()):
            if pd.isna(original) or pd.isna(current):
                continue
            original_text = str(original).strip()
            current_text = str(current).strip()
            if (
                len(original_text) > 1
                and original_text.startswith("0")
                and original_text.isdigit()
                and current_text != original_text
            ):
                try:
                    numeric_current = float(current_text)
                    if numeric_current.is_integer() and int(numeric_current) == int(original_text):
                        losses += 1
                except (TypeError, ValueError, OverflowError):
                    continue
        return losses

    def _check_temporal_pairs(
        self,
        source: pd.DataFrame,
        processed: pd.DataFrame,
        common: list[str],
        table: str,
        result: DetectorResult,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        columns = {str(c).casefold(): c for c in common}
        for start_name, end_name in self.TEMPORAL_PAIRS:
            if start_name not in columns or end_name not in columns:
                continue
            start_col, end_col = columns[start_name], columns[end_name]
            comparable_rows = min(len(source), len(processed))
            before_start = pd.to_datetime(source[start_col].iloc[:comparable_rows], errors="coerce", utc=True)
            before_end = pd.to_datetime(source[end_col].iloc[:comparable_rows], errors="coerce", utc=True)
            after_start = pd.to_datetime(processed[start_col].iloc[:comparable_rows], errors="coerce", utc=True)
            after_end = pd.to_datetime(processed[end_col].iloc[:comparable_rows], errors="coerce", utc=True)

            before_comparable = before_start.notna() & before_end.notna()
            after_comparable = after_start.notna() & after_end.notna()
            before_bad = before_comparable & (before_end < before_start)
            after_bad = after_comparable & (after_end < after_start)
            newly_introduced = int((after_bad & ~before_bad).sum())
            resolved = int((before_bad & ~after_bad).sum())
            before_count = int(before_bad.sum())
            after_count = int(after_bad.sum())

            stats[f"{start_col}->{end_col}"] = {
                "source_comparable_rows": int(before_comparable.sum()),
                "processed_comparable_rows": int(after_comparable.sum()),
                "source_violations": before_count,
                "processed_violations": after_count,
                "newly_introduced_violations": newly_introduced,
                "resolved_violations": resolved,
            }
            if newly_introduced:
                self._issue(
                    result, table, "temporal_order_violation", "HIGH",
                    column=f"{start_col},{end_col}",
                    original=newly_introduced, expected=0,
                    metadata={
                        "start_column": str(start_col),
                        "end_column": str(end_col),
                        "source_violations": before_count,
                        "processed_violations": after_count,
                        "newly_introduced_violations": newly_introduced,
                        "resolved_violations": resolved,
                        "rule": "end_timestamp_not_before_start_timestamp",
                    },
                )
        return stats

    def _check_flag_effectiveness(
        self, frame: pd.DataFrame, table: str, result: DetectorResult
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        candidates = [
            c for c in frame.columns
            if any(token in str(c).casefold() for token in ("outlier", "anomaly", "isolation_forest"))
            and pd.api.types.is_bool_dtype(frame[c])
        ]
        for column in candidates:
            counts = frame[column].value_counts(dropna=False).to_dict()
            true_count = int(frame[column].fillna(False).astype(bool).sum())
            stats[str(column)] = {
                "true_count": true_count,
                "false_count": int(len(frame) - true_count),
                "distinct_values": int(frame[column].nunique(dropna=False)),
                "value_counts": {str(k): int(v) for k, v in counts.items()},
            }
            if true_count == 0:
                self._issue(
                    result, table, "zero_yield_flag", "LOW", str(column),
                    original=0, expected="detector yield explicitly assessed",
                    metadata={
                        "flag_column": str(column),
                        "flagged_rows": 0,
                        "row_count": len(frame),
                        "note": "A zero-yield flag is not necessarily a defect; inspect calibration and detector assumptions.",
                    },
                )
        # Compare IQR and Isolation Forest flags descriptively. This measures
        # agreement only; it does not establish detector accuracy or truth.
        iqr_columns = [c for c in candidates if "iqr" in str(c).casefold()]
        isolation_columns = [c for c in candidates if "isolation" in str(c).casefold()]
        overlaps = {}
        for iqr_column in iqr_columns:
            for isolation_column in isolation_columns:
                iqr_mask = frame[iqr_column].fillna(False).astype(bool)
                isolation_mask = frame[isolation_column].fillna(False).astype(bool)
                intersection = int((iqr_mask & isolation_mask).sum())
                union = int((iqr_mask | isolation_mask).sum())
                isolation_count = int(isolation_mask.sum())
                overlaps[f"{iqr_column}|{isolation_column}"] = {
                    "iqr_flagged": int(iqr_mask.sum()),
                    "isolation_flagged": isolation_count,
                    "intersection": intersection,
                    "union": union,
                    "jaccard": round(intersection / union, 6) if union else None,
                    "isolation_subset_of_iqr": bool(
                        (isolation_mask & ~iqr_mask).sum() == 0
                    ),
                    "interpretation": "agreement statistic only; not evidence of accuracy",
                }
        stats["detector_overlap"] = overlaps
        return stats

    @staticmethod
    def _issue(
        result: DetectorResult,
        table: str,
        issue_type: str,
        severity: str,
        column: str | None = None,
        original: Any = None,
        expected: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        result.issues.append(Issue(
            table=table,
            row_index=-1,
            column=column,
            issue_type=issue_type,
            severity=severity,
            detector=PreprocessingIntegrityEvaluator.NAME,
            original_value=original,
            expected_value=expected,
            confidence=1.0,
            metadata=metadata or {},
        ))
