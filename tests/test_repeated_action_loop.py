import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from preprocessing.registry import build_action_registry, validate_action_parameters
from preprocessing.runtime import run_dataframe


class QueueProvider:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.prompts = []

    def generate_json(self, prompt, max_output_tokens=2048):
        self.prompts.append(prompt)
        if not self.decisions:
            return json.dumps({
                "action": "stop",
                "parameters": {},
                "rationale": "No further justified action.",
                "stop": True,
            })
        return json.dumps(self.decisions.pop(0))


def decision(action, parameters=None, stop=False):
    return {
        "action": action,
        "parameters": parameters or {},
        "rationale": "Regression test decision.",
        "stop": stop,
    }


class RepeatedActionLoopTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "measurement_a": [1, 2, 3, 4, 100, 5, 6, 7],
            "measurement_b": [10, 11, 12, 13, 14, 15, 16, 200],
        })

    def run_with(self, provider, max_iterations=5):
        with tempfile.TemporaryDirectory() as temp:
            report = run_dataframe(
                self.frame,
                file_name="synthetic.csv",
                output_dir=Path(temp),
                provider=provider,
                max_iterations=max_iterations,
            )
            output = pd.read_csv(report["output_file"])
            return report, output

    def test_same_action_can_run_for_different_columns(self):
        provider = QueueProvider([
            decision("flag_iqr_outliers", {"column": "measurement_a"}),
            decision("flag_iqr_outliers", {"column": "measurement_b"}),
            decision("stop", stop=True),
        ])
        report, output = self.run_with(provider, max_iterations=3)

        committed = [item for item in report["actions"] if item["status"] == "committed"]
        self.assertEqual(len(committed), 2)
        self.assertEqual(
            [item["parameters"]["columns"] for item in committed],
            [["measurement_a"], ["measurement_b"]],
        )
        self.assertIn("measurement_a__iqr_outlier_flag", output.columns)
        self.assertIn("measurement_b__iqr_outlier_flag", output.columns)
        self.assertEqual(report["status"], "completed")

    def test_multi_column_iqr_action_processes_all_requested_columns(self):
        provider = QueueProvider([
            decision("flag_iqr_outliers", {"columns": ["measurement_a", "measurement_b"]}),
            decision("stop", stop=True),
        ])
        report, output = self.run_with(provider, max_iterations=2)

        self.assertEqual(report["committed_actions"], 1)
        self.assertIn("measurement_a__iqr_outlier_flag", output.columns)
        self.assertIn("measurement_b__iqr_outlier_flag", output.columns)

    def test_invalid_column_gets_bounded_replan_before_execution(self):
        provider = QueueProvider([
            decision("flag_iqr_outliers", {"column": "not_a_real_column"}),
            decision("flag_iqr_outliers", {"column": "measurement_a"}),
            decision("stop", stop=True),
        ])
        report, output = self.run_with(provider, max_iterations=2)

        committed = [item for item in report["actions"] if item["status"] == "committed"]
        self.assertEqual(len(committed), 1)
        self.assertEqual(committed[0]["planner_attempts"], 2)
        self.assertIn("measurement_a__iqr_outlier_flag", output.columns)
        self.assertIn("validation_feedback", provider.prompts[1])

    def test_exact_duplicate_action_signature_is_blocked_but_loop_continues(self):
        provider = QueueProvider([
            decision("flag_iqr_outliers", {"column": "measurement_a"}),
            decision("flag_iqr_outliers", {"column": "measurement_a"}),
            decision("stop", stop=True),
        ])
        report, output = self.run_with(provider, max_iterations=3)

        statuses = [item["status"] for item in report["actions"]]
        self.assertEqual(statuses.count("committed"), 1)
        self.assertEqual(statuses.count("repeated_action_blocked"), 1)
        self.assertEqual(report["status"], "completed")

    def test_isolation_forest_repeats_keep_separate_flag_columns(self):
        frame = pd.DataFrame({
            "feature_a": [float(i) for i in range(25)],
            "feature_b": [float((i * 7) % 23) for i in range(25)],
        })
        provider = QueueProvider([
            decision("isolation_forest_flags", {"columns": ["feature_a"]}),
            decision("isolation_forest_flags", {"columns": ["feature_b"]}),
            decision("stop", stop=True),
        ])
        with tempfile.TemporaryDirectory() as temp:
            report = run_dataframe(
                frame,
                file_name="synthetic.csv",
                output_dir=Path(temp),
                provider=provider,
                max_iterations=3,
            )
            output = pd.read_csv(report["output_file"])
        flag_columns = [column for column in output.columns if column.startswith("__isolation_forest_anomaly_flag_")]
        self.assertEqual(len(flag_columns), 2)
        self.assertEqual(report["committed_actions"], 2)

    def test_planner_failure_is_audited_and_marks_chunk_failed(self):
        class BrokenProvider:
            def generate_json(self, prompt, max_output_tokens=2048):
                raise ConnectionError("synthetic provider outage")

        with tempfile.TemporaryDirectory() as temp:
            report = run_dataframe(
                self.frame,
                file_name="synthetic.csv",
                output_dir=Path(temp),
                provider=BrokenProvider(),
                max_iterations=2,
            )
            with open(report["action_log"], encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream if line.strip()]
        self.assertEqual(report["status"], "failed")
        self.assertEqual(events[0]["status"], "planner_failed")
        self.assertIn("traceback", events[0])

    def test_registry_exposes_parameter_schemas_and_validates_numeric_columns(self):
        specs, _ = build_action_registry()
        spec = next(item for item in specs if item.name == "flag_iqr_outliers")
        self.assertIn("parameter_schema", spec.__dict__)
        normalized = validate_action_parameters(
            self.frame,
            "flag_iqr_outliers",
            {"columns": ["measurement_b", "measurement_a"]},
        )
        self.assertEqual(normalized["columns"], ["measurement_a", "measurement_b"])

    def test_boolean_column_is_rejected_for_iqr(self):
        frame = self.frame.assign(flag=[True, False] * 4)
        with self.assertRaisesRegex(ValueError, "non-boolean numeric"):
            validate_action_parameters(frame, "flag_iqr_outliers", {"column": "flag"})


if __name__ == "__main__":
    unittest.main()
