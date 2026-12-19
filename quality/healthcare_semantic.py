"""Conservative healthcare semantic checks for common coded and temporal fields."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from models.detector_result import DetectorResult
from models.issue import Issue


class HealthcareSemanticValidator:
    NAME = "HealthcareSemanticValidator"
    ICD9_PATTERN = re.compile(r"^(?:[0-9]{3,5}|[VE][0-9]{3,4})$", re.IGNORECASE)
    ICD10_CM_PATTERN = re.compile(r"^[A-Z][0-9][0-9A-Z][0-9A-Z]{0,4}$", re.IGNORECASE)
    # ICD-10-PCS uses seven characters; the first character may be numeric.
    # I and O are excluded from the PCS character set.
    ICD10_PCS_PATTERN = re.compile(r"^[0-9A-HJ-NP-Z][0-9A-HJ-NP-Z]{6}$", re.IGNORECASE)
    TEMPORAL_PAIRS = (("admittime", "dischtime"), ("admittime", "dischargetime"), ("intime", "outtime"), ("starttime", "endtime"), ("start_time", "end_time"), ("start_date", "end_date"), ("event_start", "event_end"))

    def validate(self, dataframe: pd.DataFrame, *, table: str = "dataset") -> DetectorResult:
        result = DetectorResult(detector_name=self.NAME)
        if not isinstance(dataframe, pd.DataFrame):
            result.success = False
            result.error = "dataframe must be a pandas DataFrame"
            return result

        result.statistics.update({"table": table, "rows_evaluated": len(dataframe)})
        columns = {str(column).casefold(): column for column in dataframe.columns}
        code_column = columns.get("icd_code") or columns.get("code")
        version_column = columns.get("icd_version") or columns.get("code_version")

        if code_column is not None and version_column is not None:
            self._validate_icd(dataframe, code_column, version_column, table, result)

        los_column = columns.get("los")
        if los_column is not None:
            values = pd.to_numeric(dataframe[los_column], errors="coerce")
            invalid = values.notna() & (values < 0)
            result.statistics["nonnegative_los"] = {
                "column": str(los_column),
                "evaluated_numeric_values": int(values.notna().sum()),
                "negative_values": int(invalid.sum()),
            }
            for index in dataframe.index[invalid]:
                self._add_issue(
                    result, table, int(index), str(los_column),
                    "negative_length_of_stay", "HIGH",
                    dataframe.at[index, los_column], ">= 0",
                    {"rule": "nonnegative_length_of_stay"},
                )

        self._validate_temporal_order(dataframe, columns, table, result)
        result.statistics["issue_count"] = result.issue_count
        result.statistics["status"] = "violations_detected" if result.issues else "no_violations_detected"
        return result


    def _validate_temporal_order(self, frame, columns, table, result):
        """Flag comparable timestamp pairs whose end precedes their start."""
        temporal_stats = {}
        for start_name, end_name in self.TEMPORAL_PAIRS:
            start_column, end_column = columns.get(start_name), columns.get(end_name)
            if start_column is None or end_column is None:
                continue
            raw_start, raw_end = frame[start_column], frame[end_column]
            parsed_start = pd.to_datetime(raw_start, errors="coerce", utc=True)
            parsed_end = pd.to_datetime(raw_end, errors="coerce", utc=True)
            comparable = parsed_start.notna() & parsed_end.notna()
            invalid_order = comparable & (parsed_end < parsed_start)
            pair_name = f"{start_column}->{end_column}"
            temporal_stats[pair_name] = {
                "start_column": str(start_column), "end_column": str(end_column),
                "rows_evaluated": int(len(frame)), "comparable_rows": int(comparable.sum()),
                "unevaluable_rows": int((~comparable).sum()),
                "ordering_violations": int(invalid_order.sum()),
                "rule": "end_timestamp_not_before_start_timestamp",
                "timezone_normalization": "UTC",
            }
            for position in range(len(frame)):
                if not bool(invalid_order.iloc[position]):
                    continue
                self._add_issue(
                    result, table, int(position), f"{start_column},{end_column}",
                    "temporal_order_violation", "HIGH",
                    {str(start_column): raw_start.iloc[position], str(end_column): raw_end.iloc[position]},
                    f"{end_column} >= {start_column}",
                    {"rule": "end_timestamp_not_before_start_timestamp",
                     "start_column": str(start_column), "end_column": str(end_column),
                     "parsed_start_utc": parsed_start.iloc[position].isoformat(),
                     "parsed_end_utc": parsed_end.iloc[position].isoformat()},
                )
        if temporal_stats:
            result.statistics["temporal_ordering"] = temporal_stats

    def detect(self, dataset: Any, profile: Any = None) -> DetectorResult:
        """Adapter for the project's multi-table detector interface."""
        aggregate = DetectorResult(detector_name=self.NAME)
        if isinstance(dataset, pd.DataFrame):
            datasets = {"dataset": dataset}
        elif isinstance(dataset, dict):
            datasets = dataset
        else:
            aggregate.success = False
            aggregate.error = "dataset must be a DataFrame or mapping of table names to DataFrames"
            return aggregate

        for table_name, dataframe in datasets.items():
            if not isinstance(dataframe, pd.DataFrame):
                continue
            result = self.validate(dataframe, table=str(table_name))
            aggregate.issues.extend(result.issues)
            aggregate.statistics[str(table_name)] = result.statistics
            if not result.success:
                aggregate.success = False
                aggregate.error = result.error
        aggregate.statistics["tables_evaluated"] = len(aggregate.statistics)
        aggregate.statistics["issue_count"] = aggregate.issue_count
        return aggregate

    def _validate_icd(self, frame, code_column, version_column, table, result):
        invalid_code = invalid_version = 0
        missing_code = missing_version = missing_both = 0

        for position, (raw_code, raw_version) in enumerate(
            zip(frame[code_column].tolist(), frame[version_column].tolist())
        ):
            code_missing = pd.isna(raw_code) or not str(raw_code).strip()
            version_missing = pd.isna(raw_version) or not str(raw_version).strip()

            if code_missing:
                missing_code += 1
            if version_missing:
                missing_version += 1
            if code_missing and version_missing:
                missing_both += 1

            if version_missing:
                continue

            try:
                numeric_version = float(str(raw_version).strip())
                version = int(numeric_version) if numeric_version.is_integer() else None
            except (TypeError, ValueError, OverflowError):
                version = None

            if version not in (9, 10):
                invalid_version += 1
                self._add_issue(
                    result, table, int(frame.index[position]), str(version_column),
                    "unsupported_icd_version", "HIGH", raw_version, "9 or 10",
                    {"rule": "mimic_icd_version", "supported_versions": [9, 10]},
                )
                continue

            if code_missing:
                continue

            code = str(raw_code).strip().upper().replace(".", "")
            is_procedure_table = table.casefold() in {
                "hosp_d_icd_procedures", "d_icd_procedures"
            }
            if version == 9:
                pattern = self.ICD9_PATTERN
                code_system = "ICD-9-CM"
            elif is_procedure_table:
                pattern = self.ICD10_PCS_PATTERN
                code_system = "ICD-10-PCS"
            else:
                pattern = self.ICD10_CM_PATTERN
                code_system = "ICD-10-CM"
            if not pattern.fullmatch(code):
                invalid_code += 1
                self._add_issue(
                    result, table, int(frame.index[position]), str(code_column),
                    "invalid_icd_code_format", "MEDIUM", raw_code,
                    f"valid lexical form for {code_system}",
                    {
                        "rule": "mimic_icd_code_format",
                        "icd_version": version,
                        "code_system": code_system,
                        "normalized_for_validation": code,
                        "note": "Format check only; code existence and clinical meaning are not verified.",
                    },
                )

        result.statistics["icd_validation"] = {
            "code_column": str(code_column),
            "version_column": str(version_column),
            "rows": len(frame),
            "missing_code_count": missing_code,
            "missing_version_count": missing_version,
            "missing_both_count": missing_both,
            "missing_code_or_version_pairs": sum(
                1 for code, version in zip(
                    frame[code_column].tolist(), frame[version_column].tolist()
                )
                if pd.isna(code) or not str(code).strip() or pd.isna(version) or not str(version).strip()
            ),
            "invalid_versions": invalid_version,
            "invalid_code_formats": invalid_code,
            "supported_versions": [9, 10],
            "code_system": (
                "ICD-10-PCS" if table.casefold() in {"hosp_d_icd_procedures", "d_icd_procedures"}
                else "ICD-10-CM/ICD-9-CM"
            ),
        }

    @staticmethod
    def _add_issue(result, table, row_index, column, issue_type, severity, original, expected, metadata):
        result.add_issue(Issue(
            table=table, row_index=row_index, column=column,
            issue_type=issue_type, severity=severity,
            detector=HealthcareSemanticValidator.NAME,
            original_value=original, expected_value=expected,
            confidence=1.0, metadata=metadata,
        ))
