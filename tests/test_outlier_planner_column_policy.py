import json
import tempfile
import unittest

import pandas as pd

from preprocessing.registry import build_action_registry, profile_dataframe
from preprocessing.plan_executor import execute_plan_on_dataframe, validate_table_plan
from preprocessing.table_plan import generate_table_plan


class _CapturingProvider:
    def __init__(self):
        self.prompt = None

    def generate_json(self, prompt, max_output_tokens=4096):
        self.prompt = prompt
        return json.dumps({
            "actions": [],
            "rationale": "No safe outlier target is available.",
            "stop": True,
            "readiness_status": "blocked",
            "stop_reason": "no_safe_outlier_columns",
        })


class OutlierPlannerColumnPolicyTests(unittest.TestCase):
    def setUp(self):
        self.actions, _ = build_action_registry()

    def test_numeric_identifiers_are_excluded_and_eligible_columns_are_enum_constrained(self):
        frame = pd.DataFrame({
            "subject_id": [1, 2, 3],
            "hadm_id": [11, 12, 13],
            "transfer_id": [21, 22, 23],
            "charttime": pd.date_range("2024-01-01", periods=3),
            "anchor_year": [2120, 2121, 2122],
            "icd_version": [9, 9, 10],
            "seq_num": [1, 2, 3],
            "hospital_expire_flag": [0, 0, 1],
            "measurement_value": [1.0, 2.0, 3.0],
        })
        provider = _CapturingProvider()

        generate_table_plan(provider, profile_dataframe(frame), self.actions)

        self.assertIn(
            'OUTLIER_ELIGIBLE_NUMERIC_COLUMNS=["measurement_value"]',
            provider.prompt,
        )
        self.assertIn(
            'PROTECTED_NUMERIC_COLUMNS=["anchor_year", "hadm_id", "hospital_expire_flag", '
            '"icd_version", "seq_num", "subject_id", "transfer_id"]',
            provider.prompt,
        )
        catalog_json = provider.prompt.split("AVAILABLE_ACTIONS=", 1)[1].split(
            "\nCONTEXT_METADATA=", 1
        )[0]
        catalog = json.loads(catalog_json)
        catalog_by_name = {item["name"]: item for item in catalog}

        iqr_schema = catalog_by_name["flag_iqr_outliers"]["parameter_schema"]
        iqr_properties = iqr_schema["properties"]
        self.assertEqual(iqr_properties["column"]["enum"], ["measurement_value"])
        self.assertEqual(
            iqr_properties["columns"]["items"]["enum"],
            ["measurement_value"],
        )

        isolation_schema = catalog_by_name["isolation_forest_flags"]["parameter_schema"]
        self.assertEqual(
            isolation_schema["properties"]["columns"]["items"]["enum"],
            ["measurement_value"],
        )
        self.assertIn("parameter schemas also enumerate the permitted columns", provider.prompt)

    def test_no_outlier_actions_are_exposed_when_table_has_no_eligible_numeric_columns(self):
        frame = pd.DataFrame({
            "subject_id": [1, 2, 3],
            "hadm_id": [11, 12, 13],
            "transfer_id": [21, 22, 23],
            "icd_version": [9, 9, 10],
            "seq_num": [1, 2, 3],
            "anchor_year": [2120, 2121, 2122],
        })
        provider = _CapturingProvider()

        generate_table_plan(provider, profile_dataframe(frame), self.actions)

        self.assertIn('OUTLIER_ELIGIBLE_NUMERIC_COLUMNS=[]', provider.prompt)
        self.assertIn(
            'PROTECTED_NUMERIC_COLUMNS=["anchor_year", "hadm_id", "icd_version", '
            '"seq_num", "subject_id", "transfer_id"]',
            provider.prompt,
        )
        self.assertNotIn('"name": "flag_iqr_outliers"', provider.prompt)
        self.assertNotIn('"name": "isolation_forest_flags"', provider.prompt)
        self.assertIn("both outlier actions are intentionally absent from AVAILABLE_ACTIONS", provider.prompt)

    def test_executor_rejects_numeric_code_sequence_year_and_flag_targets(self):
        frame = pd.DataFrame({
            "icd_version": [9] * 15 + [10] * 15,
            "seq_num": list(range(1, 31)),
            "anchor_year": list(range(2120, 2150)),
            "hospital_expire_flag": [0] * 29 + [1],
            "measurement_value": [float(value) for value in range(30)],
        })

        for column in ("icd_version", "seq_num", "anchor_year", "hospital_expire_flag"):
            for action, parameters in (
                ("flag_iqr_outliers", {"column": column}),
                ("isolation_forest_flags", {"columns": [column]}),
            ):
                with self.subTest(column=column, action=action):
                    plan = {"actions": [{"action": action, "parameters": parameters}]}
                    result = validate_table_plan(frame, plan)
                    self.assertFalse(result["valid"])
                    self.assertIn("Protected identifier/time", result["errors"][0]["error"])

                    with tempfile.TemporaryDirectory() as temp:
                        processed, report = execute_plan_on_dataframe(
                            frame,
                            plan,
                            archive_dir=temp,
                            run_id="protected-column",
                            chunk_number=1,
                        )
                    self.assertEqual(report["status"], "failed")
                    pd.testing.assert_frame_equal(processed, frame)


if __name__ == "__main__":
    unittest.main()
