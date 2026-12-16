import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from unittest.mock import patch

from orchestration.runner import run_langgraph_dataset_workflow


class _SequenceProvider:
    def __init__(self):
        self.validated_responses = [
            {"task": "file_selection", "selected_file": "table_a", "rationale": "Select first table."},
            {"task": "file_selection", "selected_file": "table_b", "rationale": "Select second table."},
        ]
        self.plan_responses = [
            {"actions": [], "rationale": "No justified transformations.", "stop": True, "readiness_status": "ideal", "stop_reason": "no_safe_action_required"},
            {"actions": [], "rationale": "No justified transformations.", "stop": True, "readiness_status": "ideal", "stop_reason": "no_safe_action_required"},
        ]
        self.plan_prompts = []
        self.last_provider = "test"
        self.last_model = "stub"
        self.preferred_provider = "test"

    def generate_json_validated(self, prompt, expected_task, max_output_tokens=4096):
        response = self.validated_responses.pop(0)
        if response["task"] != expected_task:
            raise AssertionError("Unexpected validated task.")
        return json.dumps(response)

    def generate_json(self, prompt, max_output_tokens=4096):
        self.plan_prompts.append(prompt)
        return json.dumps(self.plan_responses.pop(0))


class _Pipeline:
    def __init__(self):
        self.provider = _SequenceProvider()


class LangGraphDatasetIntegrationTests(unittest.TestCase):
    def test_two_tables_use_one_plan_each_and_execute_without_chunk_llm_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            for table in ("table_a", "table_b"):
                source = root / f"{table}.csv"
                pd.DataFrame({"record_id": [1, 2, 3], "value": [10.0, 20.0, 30.0]}).to_csv(source, index=False)
                files[table] = source

            result = run_langgraph_dataset_workflow(
                files,
                root / "outputs",
                pipeline=_Pipeline(),
                max_files=2,
            )

            self.assertEqual(result["selection_order"], ["table_a", "table_b"])
            self.assertEqual(result["files_selected"], 2)
            self.assertEqual(result["files"]["table_a"]["status"], "completed")
            self.assertEqual(result["files"]["table_b"]["status"], "completed")
            self.assertTrue(Path(result["graph_visualization"]).is_file())
            self.assertTrue(Path(result["checkpoint_db"]).is_file())
            for table in files:
                execution_report = Path(result["files"][table]["execution_report"])
                report = json.loads(execution_report.read_text(encoding="utf-8"))
                self.assertEqual(report["llm_calls_during_chunk_execution"], 0)
                self.assertEqual(report["plan_action_count"], 0)
                evaluation = result["files"][table]["evaluation"]["data_quality"]
                self.assertEqual(evaluation["status"], "completed")
                dq_report = Path(evaluation["report_path"])
                self.assertTrue(dq_report.is_file())
                dq_payload = json.loads(dq_report.read_text(encoding="utf-8"))
                self.assertEqual(dq_payload["status"], "completed")
                self.assertEqual(dq_payload["integrity"]["issue_count"], 0)


    def test_cross_table_integrity_runs_after_selected_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            patients = root / "patients.csv"
            admissions = root / "admissions.csv"
            pd.DataFrame({"subject_id": [1, 2, 3]}).to_csv(patients, index=False)
            pd.DataFrame({"subject_id": [1, 2, 999]}).to_csv(admissions, index=False)

            pipeline = _Pipeline()
            pipeline.provider.validated_responses = [
                {"task": "file_selection", "selected_file": "patients", "rationale": "Parent table."},
                {"task": "file_selection", "selected_file": "admissions", "rationale": "Child table."},
            ]
            profiles = {
                "patients": {
                    "columns": {"subject_id": {"semantic_type": "identifier"}},
                    "keys": {"primary_keys": ["subject_id"], "foreign_keys": []},
                },
                "admissions": {
                    "columns": {"subject_id": {"semantic_type": "identifier"}},
                    "keys": {"primary_keys": [], "foreign_keys": ["subject_id"]},
                },
            }

            result = run_langgraph_dataset_workflow(
                {"patients": patients, "admissions": admissions},
                root / "outputs",
                pipeline=pipeline,
                max_files=2,
                profile_reports=profiles,
            )

            cross_table = result["cross_table_integrity"]
            self.assertEqual(cross_table["status"], "completed")
            self.assertEqual(cross_table["datasets_loaded"], 2)
            self.assertGreaterEqual(cross_table["validated_relationships"], 1)
            self.assertEqual(cross_table["fuzzy_matching_allowed"], False)
            self.assertEqual(cross_table["issue_count"], 1)
            self.assertTrue(Path(result["cross_table_integrity_report"]).is_file())
            issue = cross_table["issues"][0]
            self.assertEqual(issue["metadata"]["orphan_rows"], 1)
            self.assertEqual(issue["metadata"]["validation_scope"], "bounded_detection_samples")

    def test_table_runs_iteratively_until_llm_declares_ideal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({"record_id": [1, 2, 3, 4, 5], "value": [1.0, 2.0, 3.0, 4.0, 100.0]}).to_csv(source, index=False)

            pipeline = _Pipeline()
            pipeline.provider.validated_responses = [
                {"task": "file_selection", "selected_file": "table_a", "rationale": "Select the test table."}
            ]
            pipeline.provider.plan_responses = [
                {
                    "actions": [
                        {
                            "action": "flag_iqr_outliers",
                            "parameters": {"column": "value"},
                            "rationale": "Flag statistically extreme values without deleting clinical measurements.",
                        }
                    ],
                    "rationale": "The current profile supports an outlier review flag.",
                    "stop": False,
                    "readiness_status": "needs_work",
                },
                {
                    "actions": [],
                    "rationale": "The flag is present and no further safe action is justified.",
                    "stop": True,
                    "readiness_status": "ideal",
                    "stop_reason": "preprocessing_objective_met",
                },
            ]

            result = run_langgraph_dataset_workflow(
                {"table_a": source},
                root / "outputs",
                pipeline=pipeline,
                max_files=1,
            )

            item = result["files"]["table_a"]
            self.assertEqual(item["status"], "completed")
            self.assertEqual(item["table_iterations"], 1)
            self.assertEqual(item["readiness_status"], "ideal")
            self.assertEqual(len(item["iteration_history"]), 1)
            self.assertEqual(len(pipeline.provider.plan_prompts), 2)
            self.assertIn("value__iqr_outlier_flag", pipeline.provider.plan_prompts[1])
            self.assertIn("previous_evaluation_summary", pipeline.provider.plan_prompts[1])
            self.assertIn("evaluation_gate", pipeline.provider.plan_prompts[1])
            self.assertIn("integrity_issue_type_counts", pipeline.provider.plan_prompts[1])

            processed = pd.read_csv(item["processed_file"])
            self.assertIn("value__iqr_outlier_flag", processed.columns)
            self.assertTrue(processed["value__iqr_outlier_flag"].any())

            proposed_plan = Path(item["preprocessing_plan"])
            validated_plan = Path(item["validated_preprocessing_plan"])
            self.assertTrue(proposed_plan.is_file())
            self.assertTrue(validated_plan.is_file())
            self.assertNotEqual(proposed_plan, validated_plan)


    def test_preprocessing_row_cap_is_independent_of_profile_row_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({
                "record_id": [1, 2, 3, 4],
                "value": [10.0, 20.0, 30.0, 40.0],
            }).to_csv(source, index=False)

            pipeline = _Pipeline()
            pipeline.provider.validated_responses = [
                {"task": "file_selection", "selected_file": "table_a", "rationale": "Select test table."}
            ]
            pipeline.provider.plan_responses = [
                {"actions": [], "rationale": "No transformations required.",
                 "stop": True, "readiness_status": "ideal", "stop_reason": "no_safe_action_required"}
            ]

            with patch("config.PREPROCESSING_MAX_ROWS", 2), patch("config.PROFILE_MAX_ROWS", 20000):
                result = run_langgraph_dataset_workflow(
                    {"table_a": source}, root / "outputs", pipeline=pipeline, max_files=1
                )

            item = result["files"]["table_a"]
            processed = pd.read_csv(item["processed_file"])
            self.assertEqual(len(processed), 2)
            self.assertEqual(item["rows_processed"], 2)
            self.assertEqual(item["evaluation"]["rows_before"], 2)
            self.assertEqual(item["evaluation"]["rows_after"], 2)
            self.assertEqual(result["preprocessing_row_limit"], 2)


if __name__ == "__main__":
    unittest.main()
