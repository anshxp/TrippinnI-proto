import pandas as pd

from profiling.fuzzy_duplicate_profiler import FuzzyDuplicateProfiler
from profiling.profiler import DatasetProfilerEngine


def test_fuzzy_duplicate_profile_reports_similar_text_values_and_excludes_ids():
    frame = pd.DataFrame(
        {
            "admission_location": [
                "EMERGENCY ROOM",
                "EMERGENCY ROO",
                "HOME",
                "HOME",
            ],
            "subject_id": ["1234", "1235", "1236", "1237"],
        }
    )
    column_profiles = {
        "admission_location": {"semantic_type": "categorical"},
        "subject_id": {"semantic_type": "identifier"},
    }

    result = FuzzyDuplicateProfiler().profile(frame, column_profiles)

    assert "admission_location" in result["columns_checked"]
    assert "subject_id" not in result["columns_checked"]
    assert result["candidate_pair_count"] >= 1

    candidate_pairs = result["columns"]["admission_location"]["candidate_pairs"]
    assert any(
        pair["value_a"] == "emergency roo"
        and pair["value_b"] == "emergency room"
        for pair in candidate_pairs
    )
    assert "not confirmed duplicate records" in result["note"]


def test_chunked_profiler_embeds_fuzzy_duplicate_diagnosis_in_report(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        {
            "admission_location": [
                "EMERGENCY ROOM",
                "EMERGENCY ROO",
                "HOME",
                "HOME",
            ],
            "insurance": ["Medicare", "Medicare", "Private", "Private"],
        }
    )
    engine = DatasetProfilerEngine(output_dir=tmp_path)
    monkeypatch.setattr(engine.writer, "save", lambda *args, **kwargs: None)

    report, returned_sample = engine.profile_chunks(
        "fuzzy_duplicate_test",
        [frame.iloc[:2], frame.iloc[2:]],
        sample_size=10,
        sample_seed=42,
    )

    duplicate_report = report["dataset"]["duplicate_analysis"]
    fuzzy_report = duplicate_report["fuzzy_value_matching"]

    assert duplicate_report["exact_duplicate_rows"] == 1
    assert fuzzy_report["scope"] == "full_dataframe"
    assert fuzzy_report["candidate_pair_count"] >= 1
    assert fuzzy_report["rows_in_scope"] == 4
    assert returned_sample is not None
    assert len(returned_sample) == 4


def test_chunked_fuzzy_sample_is_capped_independently_of_requested_sample(monkeypatch, tmp_path):
    import config

    frame = pd.DataFrame(
        {
            "admission_location": [
                "EMERGENCY ROOM", "EMERGENCY ROO", "HOME", "HOME",
                "CLINIC", "CLINIC", "URGENT CARE", "URGENT CARE",
            ],
            "insurance": [
                "Medicare", "Medicare", "Private", "Private",
                "Medicaid", "Medicaid", "Other", "Other",
            ],
        }
    )
    monkeypatch.setattr(config, "MAX_ROWS_FOR_DETECTION", 3)
    engine = DatasetProfilerEngine(output_dir=tmp_path)
    monkeypatch.setattr(engine.writer, "save", lambda *args, **kwargs: None)

    report, returned_sample = engine.profile_chunks(
        "fuzzy_duplicate_cap_test",
        [frame.iloc[:3], frame.iloc[3:]],
        sample_size=7,
        sample_seed=11,
    )

    fuzzy_report = report["dataset"]["duplicate_analysis"]["fuzzy_value_matching"]
    assert fuzzy_report["scope"] == "bounded_sample"
    assert fuzzy_report["rows_in_scope"] == 3
    assert returned_sample is not None
    assert len(returned_sample) == 7


def test_chunked_profiler_runs_fuzzy_profile_without_return_sample(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        {"admission_location": ["EMERGENCY ROOM", "EMERGENCY ROO", "HOME"]}
    )
    engine = DatasetProfilerEngine(output_dir=tmp_path)
    monkeypatch.setattr(engine.writer, "save", lambda *args, **kwargs: None)

    report, returned_sample = engine.profile_chunks(
        "fuzzy_no_return_sample",
        [frame],
        sample_size=None,
    )

    fuzzy_report = report["dataset"]["duplicate_analysis"]["fuzzy_value_matching"]
    assert fuzzy_report["rows_in_scope"] == 3
    assert fuzzy_report["scope"] == "full_dataframe"
    assert returned_sample is None


def test_chunked_profiler_rejects_nonpositive_sample_size(monkeypatch, tmp_path):
    engine = DatasetProfilerEngine(output_dir=tmp_path)
    monkeypatch.setattr(engine.writer, "save", lambda *args, **kwargs: None)

    try:
        engine.profile_chunks("invalid_sample", [], sample_size=0)
    except ValueError as exc:
        assert "positive integer" in str(exc)
    else:
        raise AssertionError("Expected ValueError for sample_size=0")
