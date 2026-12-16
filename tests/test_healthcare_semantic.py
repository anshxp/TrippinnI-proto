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
