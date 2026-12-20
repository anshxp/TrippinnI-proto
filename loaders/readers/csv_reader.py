from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd


class CsvReader:
    """
    Responsible only for reading CSV files.

    Supports:
    - .csv
    - .csv.gz

    This class does NOT:
    - discover files
    - validate datasets
    - cache DataFrames
    - infer schemas
    """

    SUPPORTED_EXTENSIONS = {
        ".csv",
        ".csv.gz",
    }

    def __init__(self, **read_csv_kwargs):
        self.read_csv_kwargs = read_csv_kwargs

    def _read_options(self, *, chunksize: int | None = None) -> dict:
        """Build pandas options while keeping mixed-type inference consistent."""
        options = dict(self.read_csv_kwargs)
        options.setdefault("low_memory", False)
        if chunksize is not None:
            options["chunksize"] = chunksize
        return options

    def read(self, file_path: str | Path) -> pd.DataFrame:
        """Read a CSV or compressed CSV into a DataFrame."""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")

        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.name}")

        # low_memory=False makes pandas infer each column consistently
        # instead of emitting repeated mixed-type DtypeWarnings while
        # processing the file in internal low-memory passes.
        return pd.read_csv(file_path, **self._read_options())

    def read_chunks(
        self,
        file_path: str | Path,
        chunksize: int = 100000,
        max_rows: int | None = None,
        prefix_fraction: float = 1.0,
        total_rows: int | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Read a bounded prefix of a CSV without scanning later rows.

        When max_rows is provided, it takes precedence and pandas stops after
        that many data rows. The legacy fraction arguments remain supported
        for existing callers.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")

        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.name}")

        if chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")
        if max_rows is not None and max_rows <= 0:
            raise ValueError("max_rows must be greater than zero")
        if max_rows is None:
            if not 0 < prefix_fraction <= 1:
                raise ValueError("prefix_fraction must be in the interval (0, 1]")
            if prefix_fraction < 1.0 and (total_rows is None or total_rows <= 0):
                raise ValueError(
                    "total_rows is required when reading a prefix smaller than 100%"
                )

        options = self._read_options(chunksize=chunksize)

        if max_rows is not None:
            options["nrows"] = int(max_rows)
        elif prefix_fraction < 1.0:
            options["nrows"] = max(1, int(total_rows * prefix_fraction))

        return pd.read_csv(file_path, **options)

    def count_rows(
        self,
        file_path: str | Path,
        *,
        chunksize: int = 100_000,
        max_file_size_mb: float | None = None,
    ) -> int:
        """Count rows in a CSV using bounded-memory chunked reads.

        The optional size limit is retained for callers that explicitly want
        to prohibit full scans. By default, this method can count large CSV/CSV.GZ
        files without materializing them in RAM; compressed files still require
        a full decompression/read pass.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.name}")
        if chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")

        size_mb = file_path.stat().st_size / (1024 ** 2)
        if max_file_size_mb is not None and size_mb > max_file_size_mb:
            raise ValueError(
                f"Cannot count rows for {file_path.name}: "
                f"{size_mb:.1f} MB exceeds configured limit "
                f"{max_file_size_mb:.1f} MB"
            )

        options = self._read_options(chunksize=chunksize)
        total = 0
        for chunk in pd.read_csv(file_path, **options):
            total += len(chunk)
        return total

    def supports(self, file_path: str | Path) -> bool:
        """Return True if this reader supports the file."""
        path = Path(file_path)
        suffix = "".join(path.suffixes[-2:]).lower()

        if suffix == ".csv.gz":
            return True

        return path.suffix.lower() == ".csv"
