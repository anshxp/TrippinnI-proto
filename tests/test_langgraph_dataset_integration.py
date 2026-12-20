import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from unittest.mock import patch

from orchestration.runner import run_langgraph_dataset_workflow
from core.orchestrator import select_llm_guided_source_files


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
    def test_strict_source_allowlist_excludes_every_unrequested_table(self):
        catalog = {
            "hosp_patients": Path("patients.csv.gz"),
            "hosp_admissions": Path("admissions.csv.gz"),
            "hosp_transfers": Path("transfers.csv.gz"),
            "hosp_diagnoses_icd": Path("diagnoses_icd.csv.gz"),
            "hosp_procedures_icd": Path("procedures_icd.csv.gz"),
            "hosp_labevents": Path("labevents.csv.gz"),
        }
        requested = (
            "hosp_patients", "hosp_admissions", "hosp_transfers",
            "hosp_diagnoses_icd", "hosp_procedures_icd",
        )
        selected = select_llm_guided_source_files(catalog, requested, 5)
        self.assertEqual(list(selected), list(requested))
        self.assertNotIn("hosp_labevents", selected)

    def test_strict_source_allowlist_fails_on_missing_table_or_too_small_limit(self):
        catalog = {"hosp_patients": Path("patients.csv.gz")}
        with self.assertRaisesRegex(ValueError, "missing from the loader catalog"):
            select_llm_guided_source_files(catalog, ("hosp_patients", "hosp_admissions"), 2)
        with self.assertRaisesRegex(ValueError, "must be at least"):
            select_llm_guided_source_files(catalog, ("hosp_patients",), 0)

    def test_strict_batch_falls_back_when_table_selector_provider_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            for table in ("table_a", "table_b"):
                source = root / f"{table}.csv"
                pd.DataFrame({"record_id": [1, 2], "value": [10.0, 20.0]}).to_csv(source, index=False)
                files[table] = source
            pipeline = _Pipeline()

            def unavailable(*args, **kwargs):
                raise RuntimeError("provider unavailable")

            pipeline.provider.generate_json_validated = unavailable
            pipeline.provider.plan_responses = [
                {"actions": [], "rationale": "No changes.", "stop": True, "readiness_status": "ideal"},
                {"actions": [], "rationale": "No changes.", "stop": True, "readiness_status": "ideal"},
            ]
            with patch("config.LLM_GUIDED_REQUIRE_ALL_TABLES", True):
                result = run_langgraph_dataset_workflow(
                    files, root / "outputs", pipeline=pipeline, max_files=2
                )
            self.assertEqual(result["selection_order"], ["table_a", "table_b"])
            self.assertEqual(result["files_selected"], 2)
            self.assertEqual(result["remaining_files"], [])

    def test_strict_batch_does_not_accept_llm_stop_before_all_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            for table in ("table_a", "table_b"):
                source = root / f"{table}.csv"
                pd.DataFrame({"record_id": [1, 2], "value": [10.0, 20.0]}).to_csv(source, index=False)
                files[table] = source
            pipeline = _Pipeline()
            pipeline.provider.validated_responses = [
                {"task": "file_selection", "selected_file": "STOP", "rationale": "Stop early."},
                {"task": "file_selection", "selected_file": "STOP", "rationale": "Stop early again."},
            ]
            pipeline.provider.plan_responses = [
                {"actions": [], "rationale": "No changes.", "stop": True, "readiness_status": "ideal"},
                {"actions": [], "rationale": "No changes.", "stop": True, "readiness_status": "ideal"},
            ]
            with patch("config.LLM_GUIDED_REQUIRE_ALL_TABLES", True):
                result = run_langgraph_dataset_workflow(
                    files, root / "outputs", pipeline=pipeline, max_files=2
                )
            self.assertEqual(result["selection_order"], ["table_a", "table_b"])
            self.assertEqual(result["files_selected"], 2)
            self.assertEqual(result["remaining_files"], [])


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


    def test_transient_planner_failure_retries_without_reexecuting_completed_iteration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({
                "record_id": [1, 2, 3, 4, 5],
                "value": [1.0, 2.0, 3.0, 4.0, 100.0],
            }).to_csv(source, index=False)

            class FlakyProvider(_SequenceProvider):
                def __init__(self):
                    super().__init__()
                    self.plan_calls = 0
                    self.plan_responses = [
                        {
                            "actions": [{
                                "action": "flag_iqr_outliers",
                                "parameters": {"columns": ["value"]},
                                "rationale": "Flag the observed numeric extreme.",
                            }],
                            "rationale": "A diagnostic flag is justified.",
                            "stop": False,
                            "readiness_status": "needs_work",
                        },
                        {
                            "actions": [],
                            "rationale": "No further safe action is justified.",
                            "stop": True,
                            "readiness_status": "ideal",
                            "stop_reason": "preprocessing_objective_met",
                        },
                    ]

                def generate_json(self, prompt, max_output_tokens=4096):
                    self.plan_calls += 1
                    if self.plan_calls == 2:
                        raise RuntimeError(
                            "ConnectionError: DNS name resolution failed to resolve provider"
                        )
                    return json.dumps(self.plan_responses.pop(0))

            pipeline = _Pipeline()
            pipeline.provider = FlakyProvider()
            result = run_langgraph_dataset_workflow(
                {"table_a": source}, root / "outputs", pipeline=pipeline, max_files=1
            )

            item = result["files"]["table_a"]
            self.assertEqual(item["status"], "completed")
            self.assertEqual(item["table_iterations"], 1)
            self.assertEqual(item["planner_rounds"], 3)
            self.assertEqual(pipeline.provider.plan_calls, 3)
            self.assertEqual(len(item["iteration_history"]), 1)
            self.assertTrue(Path(item["processed_file"]).is_file())
            self.assertIn("value__iqr_outlier_flag", pd.read_csv(item["processed_file"]).columns)
            self.assertFalse(
                (Path(item["processed_file"]).parent.parent / "iteration_02").exists()
            )

    def test_exhausted_transient_planner_retries_preserve_partial_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({
                "record_id": [1, 2, 3, 4, 5],
                "value": [1.0, 2.0, 3.0, 4.0, 100.0],
            }).to_csv(source, index=False)

            class FlakyProvider(_SequenceProvider):
                def __init__(self):
                    super().__init__()
                    self.plan_calls = 0
                    self.plan_responses = [{
                        "actions": [{
                            "action": "flag_iqr_outliers",
                            "parameters": {"columns": ["value"]},
                            "rationale": "Flag the observed numeric extreme.",
                        }],
                        "rationale": "A diagnostic flag is justified.",
                        "stop": False,
                        "readiness_status": "needs_work",
                    }]

                def generate_json(self, prompt, max_output_tokens=4096):
                    self.plan_calls += 1
                    if self.plan_calls > 1:
                        raise RuntimeError(
                            "ConnectionError: DNS name resolution failed to resolve provider"
                        )
                    return json.dumps(self.plan_responses.pop(0))

            pipeline = _Pipeline()
            pipeline.provider = FlakyProvider()
            result = run_langgraph_dataset_workflow(
                {"table_a": source}, root / "outputs", pipeline=pipeline, max_files=1
            )

            item = result["files"]["table_a"]
            self.assertEqual(item["status"], "partial")
            self.assertEqual(item["failure_category"], "provider_unavailable")
            self.assertEqual(item["stop_reason"], "provider_unavailable")
            self.assertEqual(item["readiness_status"], "not_assessed")
            self.assertEqual(item["table_iterations"], 1)
            self.assertEqual(item["planner_rounds"], 3)
            self.assertTrue(Path(item["processed_file"]).is_file())
            self.assertEqual(len(item["iteration_history"]), 1)
            self.assertEqual(result["status"], "partial")

    def test_profile_and_preprocessing_row_limits_reject_values_above_20k(self):
        import config

        with patch.dict("os.environ", {"TRIPPINNI_PROFILE_MAX_ROWS": "20001"}):
            with self.assertRaisesRegex(ValueError, "must be between 1 and 20000"):
                config._read_prefix_row_limit("TRIPPINNI_PROFILE_MAX_ROWS")

        with patch.dict("os.environ", {"TRIPPINNI_PREPROCESSING_MAX_ROWS": "20001"}):
            with self.assertRaisesRegex(ValueError, "must be between 1 and 20000"):
                config._read_prefix_row_limit("TRIPPINNI_PREPROCESSING_MAX_ROWS")

        self.assertLessEqual(config.PROFILE_MAX_ROWS, config.MAX_SOURCE_PREFIX_ROWS)
        self.assertLessEqual(config.PREPROCESSING_MAX_ROWS, config.MAX_SOURCE_PREFIX_ROWS)

    def test_non_transient_planner_failure_is_not_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({"record_id": [1, 2], "value": [1.0, 2.0]}).to_csv(source, index=False)

            class InvalidProvider(_SequenceProvider):
                def __init__(self):
                    super().__init__()
                    self.plan_calls = 0

                def generate_json(self, prompt, max_output_tokens=4096):
                    self.plan_calls += 1
                    raise RuntimeError("invalid planner response schema")

            pipeline = _Pipeline()
            pipeline.provider = InvalidProvider()
            result = run_langgraph_dataset_workflow(
                {"table_a": source}, root / "outputs", pipeline=pipeline, max_files=1
            )

            item = result["files"]["table_a"]
            self.assertEqual(pipeline.provider.plan_calls, 1)
            self.assertEqual(item["status"], "blocked")
            self.assertEqual(item["failure_category"], "planner_error")
            self.assertEqual(item["stop_reason"], "planner_error")
            self.assertEqual(item["readiness_status"], "not_assessed")

if __name__ == "__main__":
    unittest.main()
