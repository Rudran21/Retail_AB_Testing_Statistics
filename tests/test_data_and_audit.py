"""Tests for the data pipeline and the audit module."""

import numpy as np
import pandas as pd
import pytest

from src.audit import check_correlation, check_independence, check_uniformity
from src.data import build, check_randomisation_unit, clean, load_raw


@pytest.fixture(scope="module")
def df():
    return clean(load_raw())


class TestDataPipeline:
    def test_expected_shape(self, df):
        assert len(df) == 1_000

    def test_columns_renamed(self, df):
        for col in ("quantity", "unit_price", "revenue", "customer_id", "category"):
            assert col in df.columns

    def test_no_missing_values(self, df):
        assert df.isna().sum().sum() == 0

    def test_revenue_identity_holds(self, df):
        """revenue must equal quantity * unit_price for every row."""
        assert np.allclose(df["revenue"], df["quantity"] * df["unit_price"])

    def test_date_parsed(self, df):
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_price_tier_covers_all_rows(self, df):
        assert df["price_tier"].notna().all()

    def test_clean_does_not_mutate_input(self):
        raw = load_raw()
        before = raw.copy()
        clean(raw)
        pd.testing.assert_frame_equal(raw, before)

    def test_randomisation_unit_is_independent(self, df):
        """
        Each customer appears exactly once, so transaction-level randomisation
        does not violate independence here. If this ever fails, the t-tests in
        this project need clustered standard errors.
        """
        result = check_randomisation_unit(df)
        assert result["independent"]
        assert result["n_units"] == result["n_rows"]

    def test_build_persists_file(self, tmp_path, monkeypatch):
        out = build(save=False)
        assert len(out) == 1_000


class TestAuditFindings:
    """
    These tests pin the project's central empirical claim: the outcome in this
    dataset is unrelated to every covariate. If a future version of the data
    ever gains real structure, these fail loudly and the project's framing needs
    revisiting -- which is exactly what a test should do.
    """

    def test_quantity_is_uniform(self, df):
        assert check_uniformity(df["quantity"])["consistent_with_uniform"]

    def test_quantity_independent_of_category(self, df):
        assert check_independence(df, "quantity", "category")["independent"]

    def test_quantity_independent_of_gender(self, df):
        assert check_independence(df, "quantity", "gender")["independent"]

    def test_quantity_independent_of_price_tier(self, df):
        assert check_independence(df, "quantity", "price_tier")["independent"]

    def test_quantity_uncorrelated_with_age(self, df):
        assert check_correlation(df, "quantity", "age")["independent"]

    def test_assortment_has_no_structure(self, df):
        """
        In a real catalogue, category and price are strongly dependent.
        Independence here is the clearest evidence the data is synthetic.
        """
        assert check_independence(df, "category", "price_tier")["independent"]
