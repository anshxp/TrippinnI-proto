import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from preprocessing.plan_executor import execute_plan_on_dataframe, validate_table_plan
from preprocessing.planned_csv_runtime import run_csv_with_plan
from preprocessing.registry import profile_dataframe
from preprocessing.table_plan import generate_table_plan


class _FakeProvider:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.last_provider = "test"
        self.last_model = "fake"

    def generate_json(self, prompt, max_output_tokens=4096):
        self.calls += 1
        return json.dumps(self.response)


class TablePlanTests(unittest.TestCase):
    def test_table_plan_is_generated_in_one_provider_call(self):
        from preprocessing.registry import build_action_registry

        frame = pd.DataFrame({"subject_id": [1, 2, 3], "value": [1.0, 2.0, 99.0]})
        specs, _ = build_action_registry()
        provider = _FakeProvider({
            "actions": [{
                "action": "flag_iqr_outliers",
                "parameters": {"columns": ["value"]},
                "rationale": "Inspect numeric extremes.",
            }],
            "rationale": "Flag the numeric field.",
            "stop": False,
        })

        plan = generate_table_plan(provider, profile_dataframe(frame), specs, max_actions=3)

        self.assertEqual(provider.calls, 1)
        self.assertEqual(plan["actions"][0]["action"], "flag_iqr_outliers")

    def test_table_plan_rejects_identifier_and_timestamp_targets(self):
        frame = pd.DataFrame({
            "subject_id": [1, 2, 3],
            "charttime": pd.date_range("2020-01-01", periods=3),
            "value": [1.0, 2.0, 3.0],
        })
        result = validate_table_plan(frame, {
            "actions": [{
                "action": "flag_iqr_outliers",
                "parameters": {"columns": ["subject_id", "value"]},
            }]
        })

        self.assertFalse(result["valid"])
        self.assertIn("Protected identifier/time", result["errors"][0]["error"])

    def test_plan_executor_applies_registered_action_without_planner(self):
        frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]})
        plan = {"actions": [{
            "action": "flag_iqr_outliers",
            "parameters": {"columns": ["value"]},
            "rationale": "Flag extreme values.",
        }]}

        with tempfile.TemporaryDirectory() as temp:
            processed, report = execute_plan_on_dataframe(
                frame, plan, archive_dir=temp, run_id="unit", chunk_number=1
            )

        self.assertEqual(report["status"], "completed")
        self.assertIn("value__iqr_outlier_flag", processed.columns)
        self.assertEqual(len(processed), len(frame))


    def test_iqr_uses_table_calibration_across_small_chunks(self):
        frame = pd.DataFrame({"value": [100.0]})
        plan = {"actions": [{
            "action": "flag_iqr_outliers",
            "parameters": {"columns": ["value"]},
            "rationale": "Apply table-level IQR bounds.",
            "calibration": {"value": {"lower": 0.0, "upper": 10.0}},
        }]}

        with tempfile.TemporaryDirectory() as temp:
            processed, report = execute_plan_on_dataframe(
                frame, plan, archive_dir=temp, run_id="calibrated-iqr", chunk_number=1
            )

        self.assertEqual(report["status"], "completed")
        self.assertTrue(bool(processed.loc[0, "value__iqr_outlier_flag"]))

    def test_fitted_isolation_forest_predicts_small_final_chunk(self):
        import joblib
        from sklearn.ensemble import IsolationForest

        training = pd.DataFrame({"value": [float(x) for x in range(30)]})
        model = IsolationForest(n_estimators=20, contamination=0.05, random_state=42, n_jobs=1)
        model.fit(training[["value"]])
        frame = pd.DataFrame({"value": [1.0, 2.0, 100.0]})
        plan = {"actions": [{
            "action": "isolation_forest_flags",
            "parameters": {"columns": ["value"], "contamination": 0.05},
            "rationale": "Use the model fitted once on the table profile.",
            "calibration": {"model_path": "", "fit_rows": 30},
        }]}

        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "table_model.joblib"
            joblib.dump(model, model_path)
            plan["actions"][0]["calibration"]["model_path"] = str(model_path)
            processed, report = execute_plan_on_dataframe(
                frame, plan, archive_dir=temp, run_id="calibrated-if", chunk_number=1
            )

        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(processed), 3)
        self.assertTrue(any(column.startswith("__isolation_forest_anomaly_flag_") for column in processed.columns))

    def test_failed_chunk_prevents_publication_of_partial_dataset(self):
        frame = pd.DataFrame({"value": [float(x) for x in range(20)] + [100.0, 101.0, 102.0]})
        plan = {"actions": [{
            "action": "isolation_forest_flags",
            "parameters": {"columns": ["value"], "contamination": 0.05},
            "rationale": "Flag multivariate anomalies.",
        }]}

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.csv"
            output_dir = Path(temp) / "out"
            frame.to_csv(source, index=False)
            result = run_csv_with_plan(
                source,
                plan=plan,
                output_dir=output_dir,
                chunksize=20,
                max_rows=23,
                archive_dir=Path(temp) / "archive",
                run_id="unit",
            )

            self.assertEqual(result["rows_processed"], 23)
            self.assertEqual(result["chunks_processed"], 2)
            self.assertEqual(result["completed_chunks"], 1)
            self.assertEqual(result["failed_chunks"], 1)
            self.assertEqual(result["status"], "partial")
            self.assertIsNone(result["output_file"])
            self.assertFalse(result["output_published"])
            self.assertFalse((output_dir / "source_processed.csv").exists())
            self.assertEqual(len(list((output_dir / "chunks").glob("*.csv"))), 2)
            self.assertEqual(result["llm_calls_during_chunk_execution"], 0)
            pd.testing.assert_frame_equal(pd.read_csv(source), frame)

            report = json.loads(Path(result["summary_report"]).read_text(encoding="utf-8"))
            self.assertIsNone(report["output_file"])
            self.assertFalse(report["output_published"])
            self.assertTrue(all(item.get("chunk_file") for item in report["chunks"]))

    def test_successful_chunks_publish_one_complete_output(self):
        frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]})
        plan = {"actions": [{
            "action": "flag_iqr_outliers",
            "parameters": {"columns": ["value"]},
            "rationale": "Flag extreme values without deleting measurements.",
            "calibration": {"value": {"lower": -100.0, "upper": 50.0}},
        }]}

        with tempfile.TemporaryDirectory() as temp:
            source = self._write_source(temp, frame)
            result = run_csv_with_plan(
                source,
                plan=plan,
                output_dir=Path(temp) / "out",
                chunksize=2,
                max_rows=4,
                archive_dir=Path(temp) / "archive",
                run_id="success",
            )
            self.assertEqual(result["status"], "completed")
            self.assertTrue(result["output_published"])
            self.assertTrue(Path(result["output_file"]).is_file())
            self.assertEqual(result["completed_chunks"], 2)
            self.assertEqual(result["failed_chunks"], 0)
            output = pd.read_csv(result["output_file"])
            self.assertEqual(len(output), 4)
            self.assertIn("value__iqr_outlier_flag", output.columns)

    @staticmethod
    def _write_source(directory, frame):
        source = Path(directory) / "source.csv"
        frame.to_csv(source, index=False)
        return source


if __name__ == "__main__":
    unittest.main()
