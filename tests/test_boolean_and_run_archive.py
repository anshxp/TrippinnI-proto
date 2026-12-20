import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from llm_guided.dataset_runner import _select_next_file, run_dataset_llm_guidance
from preprocessing.registry import iqr_flags, profile_dataframe
from profiling.statistics import StatisticsProfiler


class BooleanProfilingRegressionTests(unittest.TestCase):
    def test_boolean_columns_are_profiled_as_categorical(self):
        frame = pd.DataFrame({"flag": [True, False, True, False]})

        profile = profile_dataframe(frame)
        self.assertNotIn("numeric_summary", profile["columns"]["flag"])

        statistics = StatisticsProfiler().profile(frame["flag"])
        self.assertIn("unique", statistics)
        self.assertNotIn("mean", statistics)

    def test_streaming_boolean_statistics_do_not_subtract_booleans(self):
        profiler = StatisticsProfiler()
        state = profiler.start_streaming(is_numeric=False)
        profiler.update_streaming(state, pd.Series([True, False, True], dtype=bool))
        result = profiler.finalize_streaming(state, total_rows=3)

        self.assertEqual(result["count"], 3)
        self.assertEqual(result["unique"], 2)

    def test_column_profiler_treats_boolean_columns_as_categorical(self):
        from profiling.column_profiler import ColumnProfiler

        profiler = ColumnProfiler()
        result = profiler.profile_chunks([
            pd.DataFrame({"flag": pd.Series([True, False, True], dtype=bool)})
        ])
        self.assertEqual(result["flag"]["semantic_type"], "boolean")
        self.assertEqual(result["flag"]["statistics"]["unique"], 2)

    def test_iqr_action_rejects_boolean_columns(self):
        frame = pd.DataFrame({"flag": [True, False, True]})
        with self.assertRaisesRegex(ValueError, "non-boolean numeric"):
            iqr_flags(frame, parameters={"column": "flag"})


class SequentialSelectionRegressionTests(unittest.TestCase):
    def test_stale_table_selection_gets_one_bounded_retry(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate_json_validated(self, prompt, expected_task, max_output_tokens):
                self.calls += 1
                selected = "already_done" if self.calls == 1 else "remaining_table"
                return json.dumps({
                    "task": "file_selection",
                    "selected_file": selected,
                    "rationale": "test",
                })

        provider = Provider()
        pipeline = type("PipelineStub", (), {"provider": provider})()
        result = _select_next_file(
            pipeline, {"files": []}, ["remaining_table"], []
        )

        self.assertEqual(result["selected_file"], "remaining_table")
        self.assertEqual(result["selection_attempts"], 2)
        self.assertEqual(provider.calls, 2)

    def test_each_run_archives_reports_in_a_unique_directory(self):
        class Provider:
            def generate_json_validated(self, prompt, expected_task, max_output_tokens):
                return json.dumps({
                    "task": "file_selection",
                    "selected_file": "table_a",
                    "rationale": "test",
                })

        def fake_run_csv_chunks(source, *, output_dir, **kwargs):
            source = Path(source)
            target = Path(output_dir)
            target.mkdir(parents=True, exist_ok=True)
            processed = target / "table_a_processed.csv"
            pd.read_csv(source).to_csv(processed, index=False)
            chunk_report = target / "chunk_report.json"
            chunk_report.write_text("{}", encoding="utf-8")
            return {
                "output_file": str(processed),
                "summary_report": str(chunk_report),
                "rows_processed": 2,
                "chunks_processed": 1,
            }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "table_a.csv"
            pd.DataFrame({"value": [1, 2]}).to_csv(source, index=False)
            pipeline = type("PipelineStub", (), {"provider": Provider()})()
            output = root / "guidance_output"

            with patch(
                "llm_guided.dataset_runner.run_csv_chunks",
                side_effect=fake_run_csv_chunks,
            ):
                first = run_dataset_llm_guidance(
                    {"table_a": source}, output, pipeline=pipeline, max_files=1
                )
                second = run_dataset_llm_guidance(
                    {"table_a": source}, output, pipeline=pipeline, max_files=1
                )

            self.assertNotEqual(first["run_id"], second["run_id"])
            self.assertNotEqual(first["run_directory"], second["run_directory"])
            self.assertTrue(Path(first["run_report"]).is_file())
            self.assertTrue(Path(second["run_report"]).is_file())
            self.assertTrue(Path(second["latest_run_report"]).is_file())
            self.assertTrue(Path(first["run_directory"]).is_dir())
            self.assertTrue(Path(second["run_directory"]).is_dir())


if __name__ == "__main__":
    unittest.main()
