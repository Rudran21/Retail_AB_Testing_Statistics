"""
Loading and cleaning of the retail transaction dataset.

The cleaning here is deliberately minimal. The audit in `audit.py` establishes
that this dataset carries no relational structure, so heavy feature engineering
would be inventing signal rather than extracting it. What we do build are the
fields the experiment-design work genuinely needs: a revenue metric, a price
tier, and an explicit randomisation unit.
"""

from __future__ import annotations

import pandas as pd

from .config import RAW_FILE, CLEAN_FILE, DATA_PROCESSED

# Column renames: the raw file uses spaces and title case, which forces
# bracket-indexing everywhere and breaks `df.query` / attribute access.
COLUMN_MAP = {
    "Transaction ID": "transaction_id",
    "Date": "date",
    "Customer ID": "customer_id",
    "Gender": "gender",
    "Age": "age",
    "Product Category": "category",
    "Quantity": "quantity",
    "Price per Unit": "unit_price",
    "Total Amount": "revenue",
}


def load_raw(path=None) -> pd.DataFrame:
    """Read the raw CSV exactly as distributed, with no transformation."""
    return pd.read_csv(path or RAW_FILE)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise names and types, and derive the few fields the analysis uses.

    Returns a new frame; the input is not mutated.
    """
    out = df.rename(columns=COLUMN_MAP).copy()
    out["date"] = pd.to_datetime(out["date"])

    # Derived fields.
    out["month"] = out["date"].dt.to_period("M").astype(str)

    # Price tier. The raw file has exactly five distinct unit prices
    # (25, 30, 50, 300, 500), which fall into two obvious clusters. Binning
    # them makes the "does price affect quantity" question testable with
    # reasonable cell sizes.
    out["price_tier"] = pd.cut(
        out["unit_price"],
        bins=[0, 60, 1_000],
        labels=["low", "high"],
    )

    # The randomisation unit. Each customer_id appears exactly once in this
    # dataset, so transaction-level and customer-level randomisation coincide
    # here. We still name the unit explicitly, because assuming that identity
    # holds is one of the most common ways real A/B tests break.
    out["unit_id"] = out["customer_id"]

    return out


def check_randomisation_unit(df: pd.DataFrame) -> dict:
    """
    Verify that the randomisation unit appears at most once per row.

    If a customer contributed several transactions, transaction-level
    randomisation would violate the independence assumption of the t-test and
    standard errors would need clustering. This returns the evidence either way
    rather than silently assuming independence.
    """
    counts = df["unit_id"].value_counts()
    return {
        "n_rows": int(len(df)),
        "n_units": int(counts.size),
        "max_rows_per_unit": int(counts.max()),
        "units_with_repeats": int((counts > 1).sum()),
        "independent": bool(counts.max() == 1),
    }


def build(save: bool = True) -> pd.DataFrame:
    """Run the full load-and-clean pipeline, optionally persisting the result."""
    df = clean(load_raw())
    if save:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CLEAN_FILE, index=False)
    return df
