import pandas as pd

from llm_guided.dataset_runner import read_profile_sample
from profiling.sampling import DeterministicReservoirSampler
from profiling.profiler import DatasetProfilerEngine


def test_random_priority_sample_includes_rows_beyond_initial_prefix():
    chunks = [
        pd.DataFrame({"row_id": range(0, 100)}),
        pd.DataFrame({"row_id": range(100, 200)}),
        pd.DataFrame({"row_id": range(200, 300)}),
    ]
    sampler = DeterministicReservoirSampler(30, seed=17)
    for chunk in chunks:
        sampler.update(chunk)

    sample = sampler.dataframe()
    assert len(sample) == 30
    assert sampler.rows_seen == 300
    assert sample["row_id"].max() > 100
    assert sample["row_id"].min() < 200
    assert sampler.metadata()["sampling_design"] == "uniform_without_replacement"


def test_random_priority_sample_is_reproducible_and_chunk_boundary_independent():
    frame = pd.DataFrame({"row_id": range(500), "value": [f"v{i}" for i in range(500)]})
    first = DeterministicReservoirSampler(40, seed=123)
    second = DeterministicReservoirSampler(40, seed=123)

    for chunk in [frame.iloc[:100], frame.iloc[100:300], frame.iloc[300:]]:
        first.update(chunk)
    for chunk in [frame.iloc[:250], frame.iloc[250:]]:
        second.update(chunk)

    pd.testing.assert_frame_equal(first.dataframe(), second.dataframe())


def test_csv_profile_sample_scans_full_file_and_preserves_code_lexemes(tmp_path):
    source = tmp_path / "codes.csv"
    frame = pd.DataFrame({
        "row_id": range(250),
        "icd_code": [f"{i:05d}" for i in range(250)],
    })
    frame.to_csv(source, index=False)

    sample, metadata = read_profile_sample(
        source, rows=25, seed=7, chunksize=31
    )

    assert len(sample) == 25
    assert metadata["source_rows_scanned"] == 250
    assert metadata["source_scope"] == "entire_input_stream"
    assert metadata["source_order_bias_reduced"] is True
    assert sample["icd_code"].str.len().eq(5).all()
    assert sample["row_id"].max() > 100


def test_streaming_profiler_returns_sample_from_full_stream(monkeypatch):
    import config

    monkeypatch.setattr(config, "MAX_ROWS_FOR_DETECTION", 20)
    engine = DatasetProfilerEngine()
    monkeypatch.setattr(engine.writer, "save", lambda *args, **kwargs: None)
    first = pd.DataFrame({"row_id": range(0, 100), "value": range(0, 100)})
    second = pd.DataFrame({"row_id": range(100, 200), "value": range(100, 200)})
    third = pd.DataFrame({"row_id": range(200, 300), "value": range(200, 300)})

    report, sample = engine.profile_chunks(
        "full_stream_sampling",
        [first, second, third],
        sample_size=30,
        sample_seed=17,
    )

    assert sample is not None
    assert len(sample) == 30
    assert sample["row_id"].max() > 100
    assert report["dataset"]["sampling"]["source_rows_scanned"] == 300
    assert report["dataset"]["sampling"]["sampling_design"] == "uniform_without_replacement"
