"""Tests for conservative clinical data-quality validators."""
import unittest
import pandas as pd

from preprocessing.clinical_quality import (
    compare_cross_table_patient_values, flag_mad_outliers, profile_missingness_patterns,
    subgroup_missingness_association, validate_foreign_key, validate_numeric_bounds,
    validate_primary_key, validate_schema, validate_temporal_order, validate_table_grain,
    validate_allowed_categories,
)
from preprocessing.registry import build_action_registry, validate_action_parameters
from preprocessing.plan_executor import execute_plan_on_dataframe


class ClinicalQualityTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "subject_id": [1, 2, 2, 4],
            "hadm_id": [10, 20, 20, 40],
            "value": [1.0, 2.0, 3.0, 1000.0],
            "group": ["A", "A", "B", None],
            "status": ["valid", "unknown", "valid", "valid"],
            "start_time": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", None]),
            "end_time": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-04", None]),
        })

    def test_registry_registers_clinical_quality_actions(self):
        specs, handlers = build_action_registry()
        names = {s.name for s in specs}
        expected = {
            "profile_missingness_patterns", "validate_schema", "validate_primary_key",
            "validate_numeric_bounds", "flag_mad_outliers", "validate_allowed_categories",
            "validate_temporal_order", "subgroup_missingness_association",
        }
        self.assertTrue(expected.issubset(names))
        self.assertTrue(expected.issubset(handlers))

    def test_missingness_patterns_report_without_mechanism_claim(self):
        result = profile_missingness_patterns(self.df, columns=["value"], subgroup_columns=["group"])
        self.assertIn("interpretation_limit", result["details"])
        self.assertEqual(result["changed_records"], 0)

    def test_schema_validation_does_not_coerce(self):
        result = validate_schema(self.df, required_columns=["subject_id", "missing_field"],
                                 expected_dtypes={"value": "numeric", "group": "integer"})
        self.assertEqual(result["details"]["missing_required_columns"], ["missing_field"])
        self.assertFalse(result["details"]["dtype_checks"]["group"]["valid"])
        self.assertEqual(str(self.df["group"].dtype), "object")

    def test_primary_key_detects_duplicate_composite_keys(self):
        result = validate_primary_key(self.df, columns=["subject_id", "hadm_id"])
        self.assertEqual(result["details"]["duplicate_key_rows"], 2)
        self.assertFalse(result["details"]["valid"])

    def test_foreign_key_detects_orphans(self):
        parent = pd.DataFrame({"subject_id": [1, 2, 3]})
        child = pd.DataFrame({"subject_id": [1, 2, 9, None]})
        result = validate_foreign_key(child, parent, child_columns=["subject_id"], parent_columns=["subject_id"])
        self.assertEqual(result["details"]["orphan_reference_rows"], 1)
        self.assertEqual(result["details"]["null_reference_rows"], 1)

    def test_explicit_bounds_flag_without_clipping(self):
        original = self.df["value"].copy()
        result = validate_numeric_bounds(self.df, bounds={"value": {"min": 0, "max": 200}})
        self.assertEqual(result["details"]["columns"]["value"]["flagged_rows"], 1)
        pd.testing.assert_series_equal(self.df["value"], original)

    def test_mad_flags_outlier_and_preserves_source(self):
        result = flag_mad_outliers(self.df, columns=["value"])
        self.assertTrue(result["dataset"]["value__mad_outlier_flag"].iloc[3])
        self.assertEqual(self.df["value"].iloc[3], 1000.0)

    def test_allowed_categories_preserve_unexpected_values(self):
        result = validate_allowed_categories(self.df, allowed_values={"status": ["valid", "invalid"]})
        self.assertEqual(result["details"]["columns"]["status"]["unexpected_values"], ["unknown"])
        self.assertEqual(self.df["status"].iloc[1], "unknown")

    def test_temporal_order_flags_reversed_interval(self):
        result = validate_temporal_order(self.df, start_column="start_time", end_column="end_time")
        self.assertEqual(result["details"]["reversed_interval_rows"], 1)

    def test_table_grain_requires_declared_key(self):
        result = validate_table_grain(self.df, key_columns=["subject_id", "hadm_id"], expected_grain="one row per subject-admission")
        self.assertFalse(result["details"]["grain_contract_satisfied"])

    def test_subgroup_missingness_association_is_exploratory(self):
        result = subgroup_missingness_association(self.df, outcome_column="value", subgroup_column="group")
        self.assertIn("interpretation_limit", result["details"])

    def test_cross_table_patient_conflicts_are_not_reconciled(self):
        tables = {
            "patients": pd.DataFrame({"subject_id": [1, 2], "gender": ["F", "M"]}),
            "admissions": pd.DataFrame({"subject_id": [1, 2], "gender": ["F", "F"]}),
        }
        result = compare_cross_table_patient_values(tables, patient_key="subject_id",
                                                    columns_by_table={"patients": ["gender"], "admissions": ["gender"]})
        self.assertEqual(result["details"]["patient_attribute_conflicts"]["gender"]["patients_with_conflicts"], 1)

    def test_planner_executor_dispatches_mad_flag_action(self):
        plan = {"actions": [{"action": "flag_mad_outliers", "parameters": {"columns": ["value"]},
                             "rationale": "Robust anomaly flagging."}]}
        validation = validate_action_parameters(self.df, "flag_mad_outliers", {"columns": ["value"]})
        self.assertEqual(validation, {"columns": ["value"]})
        processed, report = execute_plan_on_dataframe(self.df, plan, archive_dir=".", run_id="test", chunk_number=1)
        self.assertEqual(report["status"], "completed")
        self.assertIn("value__mad_outlier_flag", processed.columns)


if __name__ == "__main__":
    unittest.main()
