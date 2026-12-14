from models.issue import Issue
from quality.quality_score import QualityScore


def test_healthcare_semantic_issues_contribute_to_quality_dimensions():
    issues = [
        Issue(
            table="diagnoses", row_index=3, column="icd_code",
            issue_type="invalid_icd_code_format", severity="MEDIUM",
            detector="HealthcareSemanticValidator",
        ),
        Issue(
            table="icustays", row_index=4, column="los",
            issue_type="negative_length_of_stay", severity="HIGH",
            detector="HealthcareSemanticValidator",
        ),
    ]

    result = QualityScore().calculate(issues, total_records=100, total_cells=500)

    assert result["category_scores"]["conformance"]["count"] == 1
    assert result["category_scores"]["plausibility"]["count"] == 1
    assert result["overall_score"] < 100
