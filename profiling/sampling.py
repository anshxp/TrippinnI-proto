"""Deterministic, bounded-memory sampling within a caller-bounded input stream."""
from __future__ import annotations

import numpy as np
import pandas as pd


class DeterministicReservoirSampler:
    """Uniform sample without replacement using deterministic random priorities.

    Every input row receives an independent pseudorandom priority. Keeping the
    smallest k priorities yields a simple random sample of size k, independent
    of source ordering and chunk boundaries. Memory is bounded by one input
    chunk plus the requested sample.
    """

    def __init__(self, sample_size: int, seed: int = 42):
        if int(sample_size) <= 0:
            raise ValueError("sample_size must be a positive integer")
        self.sample_size = int(sample_size)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._sample = pd.DataFrame()
        self._priorities = np.empty(0, dtype=np.float64)
        self._positions = np.empty(0, dtype=np.int64)
        self.rows_seen = 0
        self._columns: list[str] | None = None

    def update(self, chunk: pd.DataFrame) -> None:
        if not isinstance(chunk, pd.DataFrame):
            raise TypeError("Each sampling chunk must be a pandas DataFrame")
        if chunk.empty:
            return
        columns = [str(column) for column in chunk.columns]
        if self._columns is None:
            self._columns = columns
        elif columns != self._columns:
            raise ValueError("Sampling chunks must have identical columns and order")

        chunk = chunk.reset_index(drop=True)
        chunk_priorities = self._rng.random(len(chunk))
        chunk_positions = np.arange(
            self.rows_seen, self.rows_seen + len(chunk), dtype=np.int64
        )
        if self._sample.empty:
            candidates = chunk
            priorities = chunk_priorities
            positions = chunk_positions
        else:
            candidates = pd.concat([self._sample, chunk], ignore_index=True)
            priorities = np.concatenate([self._priorities, chunk_priorities])
            positions = np.concatenate([self._positions, chunk_positions])

        keep = min(self.sample_size, len(candidates))
        if len(candidates) > keep:
            selected = np.argpartition(priorities, keep - 1)[:keep]
        else:
            selected = np.arange(len(candidates), dtype=np.int64)
        selected = selected[np.argsort(positions[selected], kind="stable")]

        self._sample = candidates.iloc[selected].reset_index(drop=True).copy()
        self._priorities = priorities[selected].copy()
        self._positions = positions[selected].copy()
        self.rows_seen += len(chunk)

    def dataframe(self) -> pd.DataFrame:
        return self._sample.copy()

    def metadata(self) -> dict:
        return {
            "method": "deterministic_random_priority_sample",
            "seed": self.seed,
            "sample_size": len(self._sample),
            "source_rows_scanned": self.rows_seen,
            "source_scope": "provided_input_stream",
            "sampling_design": "uniform_without_replacement_within_provided_scope",
            "source_order_bias_reduced": True,
            "rare_subgroups_may_be_underrepresented": True,
            "memory_bound": "one_input_chunk_plus_sample",
        }
