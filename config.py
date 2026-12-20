"""Runtime configuration for the TrippinnI prototype."""

from __future__ import annotations

import os
from pathlib import Path

import psutil
from dotenv import load_dotenv

# Load project-level environment variables before reading configuration.
load_dotenv(Path(__file__).resolve().parent / ".env")

# Hardware profile: choose conservative defaults from installed system RAM.
# Explicit environment variables always override these defaults. RAM is only a
# heuristic; GPU VRAM, quantization, and other running applications also matter.
SYSTEM_RAM_GB = psutil.virtual_memory().total / (1024 ** 3)
IS_HIGH_MEMORY_SYSTEM = SYSTEM_RAM_GB >= 24
DEFAULT_CSV_CHUNK_SIZE = 10000 if IS_HIGH_MEMORY_SYSTEM else 2000
DEFAULT_MAX_ROWS_FOR_DETECTION = 10000 if IS_HIGH_MEMORY_SYSTEM else 5000

# Hosted LLM provider settings are loaded by llm_guided.providers.
# Each stage can independently prefer Gemini, Groq, or automatic ordering.
LLM_GUIDED_PROVIDER = os.getenv("TRIPPINNI_LLM_GUIDED_PROVIDER", "gemini").strip().lower()
PREPROCESSING_PROVIDER = os.getenv("TRIPPINNI_PREPROCESSING_PROVIDER", "gemini").strip().lower()
# Configure GEMINI_API_KEY and/or GROQ_API_KEY in the project .env file.
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.1

# Chunked processing configuration; lower default on the 8 GB machine.
CSV_CHUNK_SIZE = int(os.getenv("TRIPPINNI_CSV_CHUNK_SIZE", str(DEFAULT_CSV_CHUNK_SIZE)))
# Keep in-memory detection samples only when explicitly requested; reports are persisted to disk.
RETAIN_DETECTION_SAMPLES = os.getenv("TRIPPINNI_RETAIN_DETECTION_SAMPLES", "0").strip().lower() in {"1", "true", "yes"}

# Hard safety boundary shared by profiling, preprocessing, and evaluation.
MAX_SOURCE_PREFIX_ROWS = 20_000


def _read_prefix_row_limit(env_name: str, default: int = MAX_SOURCE_PREFIX_ROWS) -> int:
    """Read a positive row limit without allowing any workflow to exceed 20k."""
    raw = os.getenv(env_name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{env_name} must be an integer between 1 and {MAX_SOURCE_PREFIX_ROWS}.") from exc
    if not 1 <= value <= MAX_SOURCE_PREFIX_ROWS:
        raise ValueError(f"{env_name} must be between 1 and {MAX_SOURCE_PREFIX_ROWS}; got {value}.")
    return value


# LLM-guided preprocessing is opt-in and independently row-bounded.
# It uses PREPROCESSING_MAX_ROWS and does not depend on the profiling row cap.
PREPROCESSING_ENABLED = os.getenv("TRIPPINNI_PREPROCESSING_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
PREPROCESSING_CHUNK_SIZE = int(os.getenv("TRIPPINNI_PREPROCESSING_CHUNK_SIZE", "1000"))
# Keep preprocessing, profiling, and before/after evaluation on the same
# deterministic first-20,000-row source scope by default.
PREPROCESSING_MAX_ROWS = _read_prefix_row_limit("TRIPPINNI_PREPROCESSING_MAX_ROWS")
PREPROCESSING_MAX_ITERATIONS = int(os.getenv("TRIPPINNI_PREPROCESSING_MAX_ITERATIONS", "5"))
PREPROCESSING_ALLOW_IMPUTATION = os.getenv("TRIPPINNI_PREPROCESSING_ALLOW_IMPUTATION", "0").strip().lower() in {"1", "true", "yes"}
# Empty allowlist means the orchestrator will not preprocess any table.
PREPROCESSING_TABLES = {name.strip() for name in os.getenv("TRIPPINNI_PREPROCESSING_TABLES", "").split(",") if name.strip()}
PREPROCESSING_INCLUDE_CONNECTED_TABLES = os.getenv("TRIPPINNI_PREPROCESSING_INCLUDE_CONNECTED_TABLES", "1").strip().lower() in {"1", "true", "yes"}
PREPROCESSING_ROW_COUNT_CHUNK_SIZE = int(os.getenv("TRIPPINNI_PREPROCESSING_ROW_COUNT_CHUNK_SIZE", "100000"))

# Prototype profiling configuration.
# All profiling reads are bounded to the deterministic first 20,000 source rows
# (or all rows when a file contains fewer). No profiler scans beyond this prefix.
PROFILE_MAX_ROWS = _read_prefix_row_limit("TRIPPINNI_PROFILE_MAX_ROWS")

# Retained for explicit small-file row-count operations; capped profiling
# does not count the full source before reading its first PROFILE_MAX_ROWS.
CSV_ROW_COUNT_FALLBACK_MAX_MB = 10

# Expensive fuzzy-duplicate matching is capped within the inspected 20k prefix.
MAX_ROWS_FOR_DETECTION = int(os.getenv("TRIPPINNI_MAX_ROWS_FOR_DETECTION", str(DEFAULT_MAX_ROWS_FOR_DETECTION)))
DETECTION_SAMPLE_SEED = 42

# Approximate duplicate detection (RapidFuzz)
# Fuzzy matching is intentionally limited to text-like, non-identifier columns.
FUZZY_DUPLICATE_ENABLED = True
FUZZY_DUPLICATE_THRESHOLD = 92.0
# Ignore very short strings because edit similarity is unstable for short text.
FUZZY_DUPLICATE_MIN_LENGTH = 4
FUZZY_DUPLICATE_MAX_VALUES_PER_COLUMN = 5_000
FUZZY_DUPLICATE_MAX_MATCHES_PER_VALUE = 3

# Cross-table ML boundary matching
CROSS_TABLE_ML_ENABLED = True
CROSS_TABLE_ML_MAX_CHILD_VALUES = 1_000
CROSS_TABLE_ML_MAX_PARENT_VALUES = 10_000
CROSS_TABLE_ML_MIN_PROBABILITY = 0.995
CROSS_TABLE_ML_MIN_MARGIN = 0.05
CROSS_TABLE_ML_MIN_FUZZY_SIMILARITY = 80.0

# Advanced EHR quality thresholds
REPRESENTATION_THRESHOLD = 0.05
FAIRNESS_MISSINGNESS_GAP = 0.10
DISTRIBUTION_DRIFT_THRESHOLD = 0.20
DISTRIBUTION_SHIFT_THRESHOLD = 0.20
ROBUSTNESS_BOOTSTRAP_RANGE = 0.20
MIN_GROUP_SIZE_FOR_BIAS = 30


# Reference row counts retained for dataset metadata only. Profiling no longer
# uses percentages or requires a full-table row count.
MIMIC_V31_ROW_COUNTS = {
    "hosp_admissions": 546_028,
    "hosp_d_hcpcs": 89_208,
    "hosp_d_icd_diagnoses": 112_107,
    "hosp_d_icd_procedures": 86_423,
    "hosp_d_labitems": 1_650,
    "hosp_diagnoses_icd": 6_364_488,
    "hosp_drgcodes": 761_856,
    "hosp_emar": 42_808_593,
    "hosp_emar_detail": 87_371_064,
    "hosp_hcpcsevents": 186_074,
    "hosp_labevents": 158_374_764,
    "hosp_microbiologyevents": 3_988_224,
    "hosp_omr": 7_753_027,
    "hosp_patients": 364_627,
    "hosp_pharmacy": 17_847_567,
    "hosp_poe": 52_212_109,
    "hosp_poe_detail": 8_504_982,
    "hosp_prescriptions": 20_292_611,
    "hosp_procedures_icd": 859_655,
    "hosp_services": 593_071,
    "hosp_transfers": 2_413_581,
    "icu_icustays": 94_458,
    "icu_ingredientevents": 12_229_408,
    "icu_d_items": 4_095,
    "icu_caregiver": 454_324,
    "icu_chartevents": 432_997_491,
    "icu_datetimeevents": 9_979_761,
    "icu_inputevents": 10_953_713,
    "icu_outputevents": 5_359_395,
    "icu_procedureevents": 808_706,
}

# Local NVMe workspace (F:) for the prototype.
# Override with environment variables if the dataset/workspace lives elsewhere.
DATA_ROOT = Path(
    os.getenv(
        "TRIPPINNI_DATA_ROOT",
        r"F:\Ansh's\physionet.org\files\mimiciv\3.1",
    )
)
WORK_ROOT = Path(os.getenv("TRIPPINNI_WORK_ROOT", "F:/TrippinnI-work"))
OUTPUT_ROOT = WORK_ROOT / "outputs"


# LLM-guided file analysis is opt-in because it sends aggregate profiling
# metadata to configured hosted inference providers.
LLM_GUIDED_ENABLED = os.getenv("TRIPPINNI_LLM_GUIDED_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
LLM_GUIDED_PREFIX_ROWS = MAX_SOURCE_PREFIX_ROWS
# Maximum tables selected and preprocessed by one LLM-guided run.
LLM_GUIDED_MAX_FILES = int(os.getenv("TRIPPINNI_LLM_GUIDED_MAX_FILES", "5"))
# Optional exact catalog allowlist for the LangGraph workflow. Empty preserves legacy behavior.
LLM_GUIDED_TABLES = tuple(
    name.strip() for name in os.getenv("TRIPPINNI_LLM_GUIDED_TABLES", "").split(",") if name.strip()
)
# In strict batch mode the LLM may choose ordering, but cannot stop before all allowlisted tables are attempted.
LLM_GUIDED_REQUIRE_ALL_TABLES = os.getenv("TRIPPINNI_LLM_GUIDED_REQUIRE_ALL_TABLES", "0").strip().lower() in {"1", "true", "yes"}
