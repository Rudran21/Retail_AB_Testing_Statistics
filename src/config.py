"""
Project-wide paths and constants.

Paths are resolved relative to the repository root, which is located by walking
up from this file. Nothing here depends on the machine the code runs on, so the
notebooks work identically on a clone, on CI, and in a container.
"""

from pathlib import Path

# src/config.py -> src/ -> repo root
ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_FILE = DATA_RAW / "retail_sales_dataset.csv"
CLEAN_FILE = DATA_PROCESSED / "retail_clean.parquet"
RESULTS_FILE = REPORTS / "results.json"

# Single seed for every stochastic operation in the project. Simulations that
# need many independent streams derive them from this via
# numpy.random.default_rng(SEED).spawn(...) rather than reseeding globally.
SEED = 20240101

# Default experiment-design parameters, stated once so notebooks and tests agree.
ALPHA = 0.05
POWER = 0.80

# Retail economics used by the decision framework. These are assumptions, not
# facts from the data, and are surfaced as such wherever they are used.
GROSS_MARGIN_RATE = 0.40  # gross margin as a fraction of selling price


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for path in (DATA_PROCESSED, REPORTS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
