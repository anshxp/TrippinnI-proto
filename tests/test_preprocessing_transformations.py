"""Unit coverage for non-destructive EHR preprocessing transformations."""
from __future__ import annotations

import unittest
import tempfile

import pandas as pd

from preprocessing.registry import build_action_registry, validate_action_parameters
from preprocessing.plan_executor import execute_plan_on_dataframe, validate_table_plan
from preprocessing.transformations import (
    add_missingness_indicators,
    coerce_numeric_column,
    convert_units,
    normalize_whitespace,
    parse_datetime_column,
    standardize_categories,
)


class EHRTransformationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "subject_id": [10, 11, 12],
            "charttime": ["2025-01-01 10:00:00", "2025-01-02 11:30:00", None],
            "age": [40.0, None, 60.0],
            "status": ["  urgent  ", "routine", "urgent"],
            "score_text": ["1.5", "not recorded", "3"],
            "temperature_c": [37.0, 38.0, None],
        })

    def test_registry_exposes_existing_and_new_actions(self):
        specs, handlers = build_action_registry()
        names = {spec.name for spec in specs}
        self.assertTrue({
            "report_missingness", "report_exact_duplicates",
            "flag_iqr_outliers", "isolation_forest_flags", "median_imputation",
            "add_missingness_indicators", "normalize_whitespace",
            "standardize_categories", "parse_datetime_column",
            "coerce_numeric_column", "convert_units",
        }.issubset(names))
        self.assertEqual(names, set(handlers))

    def test_missingness_indicators_do_not_change_source(self):
        result = add_missingness_indicators(self.frame, parameters={"columns": ["age"]})
        self.assertEqual(result["dataset"]["age__missing"].tolist(), [0, 1, 0])
        self.assertTrue(result["dataset"]["age"].equals(self.frame["age"]))

    def test_whitespace_normalization_creates_derivative(self):
        result = normalize_whitespace(self.frame, parameters={"columns": ["status"]})
        self.assertEqual(result["dataset"]["status__trimmed"].tolist(), ["urgent", "routine", "urgent"])
        self.assertEqual(self.frame["status"].iloc[0], "  urgent  ")

    def test_category_mapping_is_explicit_and_preserves_unmapped(self):
        result = standardize_categories(
            self.frame,
            parameters={"column": "status", "mapping": {"urgent": "high_priority"}},
        )
        self.assertEqual(result["dataset"]["status__standardized"].tolist(), ["  urgent  ", "routine", "high_priority"])
        self.assertEqual(self.frame["status"].iloc[0], "  urgent  ")

    def test_datetime_parsing_requires_explicit_format_and_preserves_source(self):
        result = parse_datetime_column(
            self.frame,
            parameters={"column": "charttime", "format": "%Y-%m-%d %H:%M:%S"},
        )
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["dataset"]["charttime__parsed_datetime"]))
        self.assertEqual(result["dataset"]["charttime"].iloc[0], self.frame["charttime"].iloc[0])

    def test_numeric_coercion_adds_parse_failure_flag(self):
        result = coerce_numeric_column(self.frame, parameters={"column": "score_text"})
        self.assertEqual(result["dataset"]["score_text__numeric"].iloc[0], 1.5)
        self.assertEqual(result["dataset"]["score_text__numeric__parse_failed"].tolist(), [0, 1, 0])
        self.assertEqual(self.frame["score_text"].iloc[1], "not recorded")

    def test_unit_conversion_requires_explicit_units_and_preserves_source(self):
        result = convert_units(
            self.frame,
            parameters={
                "column": "temperature_c",
                "factor": 1.8,
                "offset": 32,
                "source_unit": "degC",
                "target_unit": "degF",
            },
        )
        self.assertAlmostEqual(result["dataset"]["temperature_c__converted"].iloc[0], 98.6)
        self.assertEqual(self.frame["temperature_c"].iloc[0], 37.0)

    def test_protected_identifiers_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_action_parameters(self.frame, "add_missingness_indicators", {"columns": ["subject_id"]})
        with self.assertRaises(ValueError):
            validate_action_parameters(
                self.frame,
                "parse_datetime_column",
                {"column": "subject_id", "format": "%Y"},
            )


    def test_langgraph_plan_executor_dispatches_new_action(self):
        plan = {
            "actions": [{
                "action": "parse_datetime_column",
                "parameters": {"column": "charttime", "format": "%Y-%m-%d %H:%M:%S"},
                "rationale": "Parse the explicitly formatted timestamp into a derived field.",
            }]
        }
        validation = validate_table_plan(self.frame, plan)
        self.assertTrue(validation["valid"], validation["errors"])
        with tempfile.TemporaryDirectory() as directory:
            processed, result = execute_plan_on_dataframe(
                self.frame,
                plan,
                archive_dir=directory,
                run_id="unit-test",
                chunk_number=1,
            )
        self.assertEqual(result["status"], "completed")
        self.assertIn("charttime__parsed_datetime", processed.columns)
        self.assertEqual(processed["charttime"].iloc[0], self.frame["charttime"].iloc[0])

    def test_clinical_mapping_and_unit_conversion_are_approval_gated(self):
        category_plan = {"actions": [{
            "action": "standardize_categories",
            "parameters": {"column": "status", "mapping": {"urgent": "high_priority"}},
        }]}
        unit_plan = {"actions": [{
            "action": "convert_units",
            "parameters": {"column": "temperature_c", "factor": 1.8, "offset": 32,
                           "source_unit": "degC", "target_unit": "degF"},
        }]}
        self.assertTrue(validate_table_plan(self.frame, category_plan)["approval_required"])
        self.assertTrue(validate_table_plan(self.frame, unit_plan)["approval_required"])

    def test_protected_column_detection_does_not_block_ordinary_names(self):
        self.assertEqual(
            validate_action_parameters(
                pd.DataFrame({"fluid": ["plasma", "serum"]}),
                "normalize_whitespace",
                {"columns": ["fluid"]},
            ),
            {"columns": ["fluid"]},
        )
        with self.assertRaises(ValueError):
            validate_action_parameters(self.frame, "normalize_whitespace", {"columns": ["subject_id"]})

    def test_datetime_parser_rejects_ambiguous_format_inference(self):
        with self.assertRaises(ValueError):
            validate_action_parameters(self.frame, "parse_datetime_column", {"column": "charttime"})


if __name__ == "__main__":
    unittest.main()
