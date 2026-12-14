import pandas as pd

from preprocessing.csv_io import code_column_dtypes, read_csv_prefix


def test_code_columns_are_loaded_as_strings_and_keep_leading_zeros(tmp_path):
    path = tmp_path / "diagnoses.csv"
    path.write_text(
        "icd_code,icd_version,subject_id,description\n00123,9,1001,test\n0456,9,1002,test2\n",
        encoding="utf-8",
    )

    assert code_column_dtypes(path) == {"icd_code": "string"}
    frame = read_csv_prefix(path, rows=2)

    assert frame["icd_code"].tolist() == ["00123", "0456"]
    assert str(frame["icd_code"].dtype) == "string"
    assert frame["subject_id"].tolist() == [1001, 1002]


def test_generic_code_suffix_is_preserved_but_version_column_is_not(tmp_path):
    path = tmp_path / "codes.csv"
    path.write_text("diagnosis_code,code_version\n0007,10\n", encoding="utf-8")

    frame = read_csv_prefix(path, rows=1)

    assert frame.loc[0, "diagnosis_code"] == "0007"
    assert frame.loc[0, "code_version"] == 10
