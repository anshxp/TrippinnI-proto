import json
import unittest

import pandas as pd

from preprocessing.registry import build_action_registry, profile_dataframe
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
            "measurement_value": [1.0, 2.0, 3.0],
        })
        provider = _CapturingProvider()

        generate_table_plan(provider, profile_dataframe(frame), self.actions)

        self.assertIn(
            'OUTLIER_ELIGIBLE_NUMERIC_COLUMNS=["measurement_value"]',
            provider.prompt,
        )
        self.assertIn(
            'PROTECTED_NUMERIC_COLUMNS=["hadm_id", "subject_id", "transfer_id"]',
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
        })
        provider = _CapturingProvider()

        generate_table_plan(provider, profile_dataframe(frame), self.actions)

        self.assertIn('OUTLIER_ELIGIBLE_NUMERIC_COLUMNS=[]', provider.prompt)
        self.assertIn(
            'PROTECTED_NUMERIC_COLUMNS=["hadm_id", "subject_id", "transfer_id"]',
            provider.prompt,
        )
        self.assertNotIn('"name": "flag_iqr_outliers"', provider.prompt)
        self.assertNotIn('"name": "isolation_forest_flags"', provider.prompt)
        self.assertIn("both outlier actions are intentionally absent from AVAILABLE_ACTIONS", provider.prompt)


if __name__ == "__main__":
    unittest.main()
