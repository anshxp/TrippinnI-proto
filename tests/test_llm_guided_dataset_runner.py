import tempfile
import unittest
from pathlib import Path

import pandas as pd

from llm_guided.dataset_runner import build_global_schema_map, read_prefix


class DatasetRunnerTests(unittest.TestCase):
    def test_reads_first_twenty_thousand_rows_in_source_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "events.csv"
            pd.DataFrame({
                "event_id": range(25_000),
                "value": range(25_000),
            }).to_csv(source, index=False)

            result = read_prefix(source)

            self.assertEqual(len(result), 20_000)
            self.assertEqual(int(result.iloc[0]["event_id"]), 0)
            self.assertEqual(int(result.iloc[-1]["event_id"]), 19_999)

    def test_global_schema_map_contains_only_file_names_and_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "patients.csv"
            pd.DataFrame({"subject_id": [1, 2], "gender": ["F", "M"]}).to_csv(
                source, index=False
            )

            result = build_global_schema_map({"patients": source})

            self.assertEqual(set(result), {"files"})
            self.assertEqual(
                result["files"],
                [{"file_name": "patients.csv", "columns": ["subject_id", "gender"]}],
            )


if __name__ == "__main__":
    unittest.main()
