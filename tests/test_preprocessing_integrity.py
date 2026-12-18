import pandas as pd

from quality.preprocessing_integrity import PreprocessingIntegrityEvaluator


def test_detects_icd_leading_zero_loss():
    source = pd.DataFrame({"icd_code": ["00123", "A123", "0456"]})
    processed = pd.DataFrame({"icd_code": [123, "A123", 456]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed, table="diagnoses")

    issue = next(i for i in result.issues if i.issue_type == "code_leading_zero_loss")
    assert issue.severity == "CRITICAL"
    assert issue.original_value == 2


def test_detects_temporal_order_violations():
    source = pd.DataFrame({
        "admittime": ["2025-01-01", "2025-02-01"],
        "dischtime": ["2025-01-02", "2025-02-02"],
    })
    processed = pd.DataFrame({
        "admittime": ["2025-01-01", "2025-02-03"],
        "dischtime": ["2025-01-02", "2025-02-02"],
    })

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed, table="admissions")

    issue = next(i for i in result.issues if i.issue_type == "temporal_order_violation")
    assert issue.metadata["newly_introduced_violations"] == 1


def test_detects_identifier_dtype_drift_without_value_change():
    source = pd.DataFrame({"hadm_id": pd.Series([10, 20], dtype="int64")})
    processed = pd.DataFrame({"hadm_id": pd.Series([10.0, 20.0], dtype="float64")})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    issue = next(i for i in result.issues if i.issue_type == "identifier_dtype_drift")
    assert issue.severity == "MEDIUM"
    assert issue.metadata["mismatched_values"] == 0


def test_skips_positional_identifier_comparison_when_row_count_changes():
    source = pd.DataFrame({"subject_id": [1, 2, 3]})
    processed = pd.DataFrame({"subject_id": [1, 99]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    types = {issue.issue_type for issue in result.issues}
    assert "row_count_change" in types
    assert "identifier_value_changed" not in types
    assert result.statistics["row_level_comparison"]["performed"] is False


def test_detects_new_missingness_and_zero_yield_flags():
    source = pd.DataFrame({"value": [1.0, 2.0], "iqr_outlier_flag": [False, True]})
    processed = pd.DataFrame({"value": [1.0, None], "iqr_outlier_flag": [False, False]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    assert any(i.issue_type == "missingness_regression" for i in result.issues)
    zero_yield = next(i for i in result.issues if i.issue_type == "zero_yield_flag")
    assert zero_yield.metadata["flagged_rows"] == 0


def test_identifier_comparison_preserves_significant_zeros_but_accepts_numeric_dtype_change():
    source = pd.DataFrame({"subject_id": ["1", "001"]})
    processed = pd.DataFrame({"subject_id": [1, 1]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    issue = next(i for i in result.issues if i.issue_type == "identifier_value_changed")
    assert issue.original_value == 1


def test_does_not_flag_valid_table():
    source = pd.DataFrame({
        "subject_id": [1, 2],
        "icd_code": ["00123", "A123"],
        "admittime": ["2025-01-01", "2025-02-01"],
        "dischtime": ["2025-01-02", "2025-02-02"],
        "value": [1, 2],
    })
    processed = source.copy()

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    assert result.issue_count == 0
    assert result.statistics["status"] == "no_regressions_detected"


def test_reports_iqr_isolation_overlap_as_agreement_not_accuracy():
    frame = pd.DataFrame({
        "iqr_outlier_flag": [True, True, False, False],
        "isolation_forest_flag": [True, False, False, False],
    })

    result = PreprocessingIntegrityEvaluator().evaluate(frame.copy(), frame.copy())

    overlap = result.statistics["flag_effectiveness"]["detector_overlap"][
        "iqr_outlier_flag|isolation_forest_flag"
    ]
    assert overlap["intersection"] == 1
    assert overlap["union"] == 2
    assert overlap["jaccard"] == 0.5
    assert overlap["isolation_subset_of_iqr"] is True
    assert "not evidence of accuracy" in overlap["interpretation"]


def test_preexisting_temporal_violation_is_baseline_not_a_new_regression():
    source = pd.DataFrame({
        "intime": ["2025-01-02"],
        "outtime": ["2025-01-01"],
    })
    processed = source.copy()

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    assert not any(i.issue_type == "temporal_order_violation" for i in result.issues)
    stats = result.statistics["temporal_ordering"]["intime->outtime"]
    assert stats["source_violations"] == 1
    assert stats["processed_violations"] == 1
    assert stats["newly_introduced_violations"] == 0


def test_reports_temporal_regression_even_when_total_violation_count_is_unchanged():
    source = pd.DataFrame({
        "intime": ["2025-01-02", "2025-01-01"],
        "outtime": ["2025-01-01", "2025-01-02"],
    })
    processed = pd.DataFrame({
        "intime": ["2025-01-01", "2025-01-02"],
        "outtime": ["2025-01-02", "2025-01-01"],
    })

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    issue = next(i for i in result.issues if i.issue_type == "temporal_order_violation")
    assert issue.metadata["source_violations"] == 1
    assert issue.metadata["processed_violations"] == 1
    assert issue.metadata["newly_introduced_violations"] == 1
    assert issue.metadata["resolved_violations"] == 1


def test_protected_identifier_and_code_removal_is_critical_but_other_column_removal_is_review():
    source = pd.DataFrame({
        "subject_id": [1, 2],
        "icd_code": ["001", "002"],
        "comment": ["a", "b"],
    })
    processed = source.drop(columns=["subject_id", "icd_code", "comment"])

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)
    removed = {issue.column: issue for issue in result.issues}

    assert removed["subject_id"].issue_type == "protected_column_removed"
    assert removed["subject_id"].severity == "CRITICAL"
    assert removed["icd_code"].severity == "CRITICAL"
    assert removed["comment"].issue_type == "column_removed"
    assert removed["comment"].severity == "LOW"



def test_unchanged_leading_zero_code_is_not_reported_as_loss():
    source = pd.DataFrame({"icd_code": ["00123", "00045"]})
    processed = pd.DataFrame({"icd_code": ["00123", "00045"]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    assert not any(issue.issue_type == "code_leading_zero_loss" for issue in result.issues)
    assert result.statistics["code_integrity"]["icd_code"]["leading_zero_losses"] == 0


def test_leading_zero_loss_is_reported_only_when_lexical_value_changes():
    source = pd.DataFrame({"icd_code": ["00123", "00045", "0123"]})
    processed = pd.DataFrame({"icd_code": ["123", "00045", "123.0"]})

    result = PreprocessingIntegrityEvaluator().evaluate(source, processed)

    issue = next(issue for issue in result.issues if issue.issue_type == "code_leading_zero_loss")
    assert issue.original_value == 2
