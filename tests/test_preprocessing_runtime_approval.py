import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from preprocessing.agent import ActionSpec


class PreprocessingApprovalTests(unittest.TestCase):
    def test_action_requiring_approval_is_not_executed(self):
        frame = pd.DataFrame({"lab_value": [1.0, None, 3.0]})
        handler = Mock(return_value={
            "status": "committed",
            "dataset": frame.fillna(2.0),
            "changed_records": 1,
        })
        spec = ActionSpec(
            name="median_imputation",
            module="ml",
            description="Median imputation",
            risk="review",
            requires_approval=True,
        )
        planner = Mock()
        planner.choose_action.return_value = {
            "action": "median_imputation",
            "parameters": {"column": "lab_value"},
            "rationale": "Missing numeric values detected",
            "stop": False,
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch("preprocessing.runtime.build_action_registry", return_value=([spec], {"median_imputation": handler})), patch(
                "preprocessing.runtime.HostedLLMPlanner", return_value=planner
            ):
                from preprocessing.runtime import run_dataframe

                result = run_dataframe(
                    frame,
                    file_name="labs.csv",
                    output_dir=directory,
                    allow_imputation=True,
                    max_iterations=2,
                )

            handler.assert_not_called()
            self.assertTrue(pd.isna(frame.loc[1, "lab_value"]))
            saved = pd.read_csv(result["output_file"])
            self.assertTrue(pd.isna(saved.loc[1, "lab_value"]))
            action = result["actions"][0]
            self.assertEqual(action["status"], "approval_required")
            self.assertTrue(action["requires_approval"])
            self.assertIn("explicit human approval", action["error"])

            report = json.loads(Path(result["report_file"]).read_text(encoding="utf-8"))
            self.assertEqual(report["actions"][0]["status"], "approval_required")


if __name__ == "__main__":
    unittest.main()
