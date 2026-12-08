import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from llm_guided.dataset_runner import run_dataset_llm_guidance


class _SelectionProvider:
    def __init__(self):
        self.calls = []
        self.output_token_limits = []
        self.order = ["table_c", "table_a", "table_b", "table_d", "table_e"]

    def generate_json_validated(self, prompt, expected_task, max_output_tokens=4096):
        self.assert_task = expected_task
        self.output_token_limits.append(max_output_tokens)
        remaining_line = prompt.split("REMAINING_TABLES=", 1)[1].split(
            "\nCOMPLETED_TABLE_SUMMARIES=", 1
        )[0]
        remaining = json.loads(remaining_line)
        selected = next(name for name in self.order if name in remaining)
        self.calls.append((selected, "COMPLETED_TABLE_SUMMARIES=" in prompt, prompt))
        return json.dumps({
            "task": "file_selection",
            "selected_file": selected,
            "rationale": "Test sequence",
        })


class SequentialWorkflowTests(unittest.TestCase):
    def test_selects_and_processes_only_five_files_in_llm_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            for name in ["table_a", "table_b", "table_c", "table_d", "table_e", "table_f"]:
                path = root / f"{name}.csv"
                pd.DataFrame({"id": [1, 2], "value": [None, 3]}).to_csv(path, index=False)
                files[name] = path

            provider = _SelectionProvider()
            pipeline = type("PipelineStub", (), {"provider": provider})()
            processed_order = []

            def fake_run_csv_chunks(source, *, output_dir, **kwargs):
                self.assertEqual(kwargs["max_rows"], 20_000)
                source = Path(source)
                target_dir = Path(output_dir)
                target_dir.mkdir(parents=True, exist_ok=True)
                output = target_dir / f"{source.stem}_processed.csv"
                pd.read_csv(source).to_csv(output, index=False)
                report = target_dir / "chunk_report.json"
                report.write_text("{}", encoding="utf-8")
                processed_order.append(source.stem)
                return {
                    "output_file": str(output),
                    "summary_report": str(report),
                    "rows_processed": 2,
                    "chunks_processed": 1,
                }

            with patch("llm_guided.dataset_runner.run_csv_chunks", side_effect=fake_run_csv_chunks):
                result = run_dataset_llm_guidance(
                    files,
                    root / "out",
                    profile_reports={
                        "table_a": {
                            "dataset": {"table_name": "table_a", "rows": 20_000, "missing_percentage": 12.5},
                            "summary": {"missing_columns": 1},
                            "columns": {
                                "value": {
                                    "pandas_dtype": "float64",
                                    "semantic_type": "numeric",
                                    "null_percentage": 12.5,
                                    "statistics": {"raw_sample_values": ["must_not_be_sent"]},
                                }
                            },
                        }
                    },
                    pipeline=pipeline,
                    max_files=5,
                )

            expected = ["table_c", "table_a", "table_b", "table_d", "table_e"]
            self.assertEqual(result["selection_order"], expected)
            self.assertEqual(processed_order, expected)
            self.assertEqual(len(provider.calls), 5)
            self.assertEqual(provider.output_token_limits, [512] * 5)
            first_prompt = provider.calls[0][2]
            self.assertIn("INITIAL_PROFILE_SUMMARIES=", first_prompt)
            self.assertIn('"semantic_type_counts":{"numeric":1}', first_prompt)
            self.assertNotIn('"null_count"', first_prompt)
            self.assertNotIn('"unique_values"', first_prompt)
            self.assertNotIn("must_not_be_sent", first_prompt)
            self.assertEqual(result["preprocessing_row_limit"], 20_000)
            self.assertTrue(Path(result["initial_profile_summaries"]).is_file())
            self.assertEqual(result["files_selected"], 5)
            self.assertEqual(result["remaining_files"], ["table_f"])
            for table in expected:
                self.assertTrue(Path(result["files"][table]["after_profile"]).is_file())
            self.assertTrue(Path(result["run_report"]).is_file())


    def test_selection_failure_writes_failure_report_without_processing(self):
        class FailingProvider:
            def generate_json_validated(self, prompt, expected_task, max_output_tokens=4096):
                raise RuntimeError("all providers unavailable")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({"id": [1], "value": [2]}).to_csv(source, index=False)
            pipeline = type("PipelineStub", (), {"provider": FailingProvider()})()

            result = run_dataset_llm_guidance(
                {"table_a": source},
                root / "out",
                pipeline=pipeline,
                max_files=1,
            )

            report_path = Path(result["run_report"])
            self.assertTrue(report_path.is_file())
            self.assertIn("__table_selection__", result["errors"])
            self.assertEqual(result["files_selected"], 0)
            self.assertEqual(result["selection_order"], ["__table_selection__"])
            self.assertEqual(result["remaining_files"], ["table_a"])
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["errors"]["__table_selection__"].split(":", 1)[0], "RuntimeError")



if __name__ == "__main__":
    unittest.main()
