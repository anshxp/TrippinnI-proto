import pandas as pd

from quality.healthcare_semantic import HealthcareSemanticValidator


def test_accepts_mimic_style_icd9_and_icd10_codes():
    frame = pd.DataFrame({
        "icd_code": ["25000", "V4581", "E119", "A123", "S52501A", "U07.1"],
        "icd_version": [9, 9, 10, 10, 10, 10],
    })
    result = HealthcareSemanticValidator().validate(frame, table="d_icd_diagnoses")
    assert result.issue_count == 0
    assert result.statistics["icd_validation"]["invalid_code_formats"] == 0


def test_detects_invalid_icd_version_and_code_format():
    frame = pd.DataFrame({
        "icd_code": ["not-a-code", "A123", "25000"],
        "icd_version": [9, 8, "unknown"],
    })
    result = HealthcareSemanticValidator().validate(frame)
    issue_types = [issue.issue_type for issue in result.issues]
    assert "invalid_icd_code_format" in issue_types
    assert issue_types.count("unsupported_icd_version") == 2


def test_detects_negative_los_but_keeps_zero_and_positive_values():
    frame = pd.DataFrame({"los": [0.0, 1.5, -0.1, None]})
    result = HealthcareSemanticValidator().validate(frame, table="icustays")
    assert result.issue_count == 1
    assert result.issues[0].issue_type == "negative_length_of_stay"
    assert result.issues[0].row_index == 2


def test_missing_code_version_pairs_are_reported_as_coverage_not_invalid():
    frame = pd.DataFrame({"icd_code": ["25000", None], "icd_version": [9, 10]})
    result = HealthcareSemanticValidator().validate(frame)
    assert result.issue_count == 0
    assert result.statistics["icd_validation"]["missing_code_or_version_pairs"] == 1


def test_semantic_validator_supports_multi_table_quality_detector_interface():
    datasets = {
        "diagnoses": pd.DataFrame({"icd_code": ["bad"], "icd_version": [9]}),
        "icustays": pd.DataFrame({"los": [1.0, -1.0]}),
    }

    result = HealthcareSemanticValidator().detect(datasets, profile={})

    assert result.statistics["tables_evaluated"] == 2
    assert result.issue_count == 2


def test_missing_code_and_version_are_counted_separately_and_fractional_version_rejected():
    frame = pd.DataFrame({
        "icd_code": ["25000", None, "A123"],
        "icd_version": [9.5, 10, None],
    })

    result = HealthcareSemanticValidator().validate(frame)
    stats = result.statistics["icd_validation"]

    assert stats["invalid_versions"] == 1
    assert stats["missing_code_count"] == 1
    assert stats["missing_version_count"] == 1
    assert stats["missing_both_count"] == 0



def test_accepts_numeric_first_icd10_pcs_procedure_codes():
    frame = pd.DataFrame({
        "icd_code": ["0BH17EZ", "30233N1", "3E0G76Z"],
        "icd_version": [10, 10, 10],
    })

    result = HealthcareSemanticValidator().validate(frame, table="hosp_d_icd_procedures")

    assert result.issue_count == 0
    assert result.statistics["icd_validation"]["invalid_code_formats"] == 0


def test_diagnosis_table_does_not_use_icd10_pcs_pattern():
    frame = pd.DataFrame({
        "icd_code": ["0BH17EZ"],
        "icd_version": [10],
    })

    result = HealthcareSemanticValidator().validate(frame, table="hosp_d_icd_diagnoses")

    assert result.issue_count == 1
    assert result.issues[0].issue_type == "invalid_icd_code_format"



def test_detects_admission_discharge_order_violation_and_accepts_equal_times():
    frame = pd.DataFrame({
        "admittime": ["2150-01-02 10:00:00", "2150-01-02 10:00:00", None],
        "dischtime": ["2150-01-02 09:00:00", "2150-01-02 10:00:00", "2150-01-03 10:00:00"],
    })
    result = HealthcareSemanticValidator().validate(frame, table="hosp_admissions")
    assert result.issue_count == 1
    issue = result.issues[0]
    assert issue.issue_type == "temporal_order_violation"
    assert issue.row_index == 0
    assert issue.severity == "HIGH"
    stats = result.statistics["temporal_ordering"]["admittime->dischtime"]
    assert stats["comparable_rows"] == 2
    assert stats["unevaluable_rows"] == 1
    assert stats["ordering_violations"] == 1


def test_detects_icu_outtime_before_intime():
    frame = pd.DataFrame({
        "intime": ["2150-03-01 12:00:00", "2150-03-01 12:00:00"],
        "outtime": ["2150-03-01 11:59:59", "2150-03-01 12:00:00"],
    })
    result = HealthcareSemanticValidator().validate(frame, table="icu_icustays")
    assert result.issue_count == 1
    assert result.issues[0].issue_type == "temporal_order_violation"
    assert result.issues[0].row_index == 0


def test_temporal_comparison_normalizes_timezone_offsets():
    frame = pd.DataFrame({
        "starttime": ["2025-01-01T10:00:00+02:00"],
        "endtime": ["2025-01-01T09:00:00+00:00"],
    })
    result = HealthcareSemanticValidator().validate(frame)
    assert result.issue_count == 0
    stats = result.statistics["temporal_ordering"]["starttime->endtime"]
    assert stats["comparable_rows"] == 1
    assert stats["ordering_violations"] == 0


def test_unparseable_temporal_values_are_not_misclassified_as_order_violations():
    frame = pd.DataFrame({
        "starttime": ["not-a-timestamp", None],
        "endtime": ["2150-01-01 10:00:00", "2150-01-01 11:00:00"],
    })
    result = HealthcareSemanticValidator().validate(frame)
    assert result.issue_count == 0
    stats = result.statistics["temporal_ordering"]["starttime->endtime"]
    assert stats["comparable_rows"] == 0
    assert stats["unevaluable_rows"] == 2
    assert stats["ordering_violations"] == 0


def test_temporal_column_matching_is_case_insensitive():
    frame = pd.DataFrame({
        "AdmitTime": ["2150-01-02 10:00:00"],
        "DischargeTime": ["2150-01-02 09:00:00"],
    })
    result = HealthcareSemanticValidator().validate(frame)
    assert result.issue_count == 1
    assert result.issues[0].issue_type == "temporal_order_violation"
