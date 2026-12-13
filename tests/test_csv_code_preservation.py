import tempfile
import unittest
from pathlib import Path

import pandas as pd

from preprocessing.csv_io import read_csv_preserving_codes
from preprocessing.planned_csv_runtime import run_csv_with_plan


class CsvCodePreservationTests(unittest.TestCase):
    def test_icd_code_leading_zeroes_survive_csv_ingestion(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "diagnoses.csv"
            pd.DataFrame({
                "icd_code": ["0010", "0031", "E800"],
                "icd_version": [9, 9, 10],
            }).to_csv(source, index=False)

            frame = read_csv_preserving_codes(source)

        self.assertEqual(frame["icd_code"].tolist(), ["0010", "0031", "E800"])
        self.assertEqual(str(frame["icd_code"].dtype), "string")

    def test_icd_code_leading_zeroes_survive_chunked_plan_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "diagnoses.csv"
            pd.DataFrame({
                "icd_code": ["0010", "0031", "E800", "0005", "0123"],
                "long_title": ["a", "b", "c", "d", "e"],
            }).to_csv(source, index=False)

            result = run_csv_with_plan(
                source,
                plan={"actions": []},
                output_dir=root / "out",
                chunksize=2,
                max_rows=5,
                archive_dir=root / "archive",
                run_id="icd-code-preservation",
            )
            output = read_csv_preserving_codes(result["output_file"])

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["rows_processed"], 5)
        self.assertEqual(
            output["icd_code"].tolist(),
            ["0010", "0031", "E800", "0005", "0123"],
        )


if __name__ == "__main__":
    unittest.main()
