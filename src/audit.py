"""
Data audit: does this dataset contain any relational structure at all?

Every analysis rests on an assumption almost nobody checks -- that the outcome
is related to *something* in the data. If it is not, then no test, no model, and
no amount of statistical care will find a real effect, and any significant
result is by definition a false positive.

The audit is cheap and runs before anything else. On this dataset it changes the
entire project, which is precisely why it belongs first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def check_uniformity(series: pd.Series) -> dict:
    """
    Chi-square goodness-of-fit against a discrete uniform distribution.

    A genuine units-per-order metric is right-skewed: most baskets hold one or
    two items, few hold many. A metric that is *flat* across its range is a
    fingerprint of `randint`, not of shopping behaviour.
    """
    counts = series.value_counts().sort_index()
    chi2, p = stats.chisquare(counts.values)
    return {
        "variable": series.name,
        "distinct_values": int(counts.size),
        "counts": counts.to_dict(),
        "chi2": float(chi2),
        "p_value": float(p),
        "consistent_with_uniform": bool(p > 0.05),
    }


def check_independence(df: pd.DataFrame, outcome: str, feature: str) -> dict:
    """
    Chi-square test of independence between the outcome and a categorical feature.

    Reports Cramer's V alongside the p-value, since with 1,000 rows a trivially
    small association can still be significant, and a non-significant result is
    more convincing when the effect size is also near zero.
    """
    table = pd.crosstab(df[outcome], df[feature])
    chi2, p, dof, _ = stats.chi2_contingency(table)

    n = table.values.sum()
    min_dim = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0

    return {
        "outcome": outcome,
        "feature": feature,
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "cramers_v": cramers_v,
        "independent": bool(p > 0.05),
    }


def check_correlation(df: pd.DataFrame, outcome: str, feature: str) -> dict:
    """Pearson and Spearman correlation for a continuous feature."""
    r, p_r = stats.pearsonr(df[feature], df[outcome])
    rho, p_rho = stats.spearmanr(df[feature], df[outcome])
    return {
        "outcome": outcome,
        "feature": feature,
        "pearson_r": float(r),
        "pearson_p": float(p_r),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "independent": bool(p_r > 0.05 and p_rho > 0.05),
    }


def predictability_check(df: pd.DataFrame, outcome: str, features: list[str]) -> dict:
    """
    Can any model beat predicting the mean, using every available feature?

    This is the audit's strongest statement. Individual independence tests can
    each miss an interaction or a non-linear relationship. A gradient-boosted
    model given all features at once will find those if they exist.

    Cross-validated R-squared is the right yardstick. Zero means the model does
    no better than the mean. *Negative* means it does worse -- it fitted noise in
    training that did not generalise, which is what happens when there is no
    signal to fit.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    X = df[features]
    y = df[outcome]

    # Detect non-numeric columns by dtype kind rather than by comparing against
    # `object`. Pandas 3 introduced a dedicated string dtype, so the older
    # `dtype == object` idiom silently misses string columns and hands raw text
    # to the model.
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough",
    )
    model = Pipeline(
        [("pre", pre), ("gbm", GradientBoostingRegressor(random_state=0))]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

    return {
        "outcome": outcome,
        "features": features,
        "cv_r2_folds": [float(s) for s in scores],
        "cv_r2_mean": float(scores.mean()),
        "beats_mean": bool(scores.mean() > 0),
    }


def run_full_audit(df: pd.DataFrame, outcome: str = "quantity") -> dict:
    """
    Complete audit of the outcome against every available covariate.

    Returns a structured verdict rather than printing, so the notebooks and the
    reproducibility script can both consume it.
    """
    categorical = ["gender", "category", "price_tier"]
    continuous = ["age", "unit_price"]

    results = {
        "uniformity": check_uniformity(df[outcome]),
        "categorical": [check_independence(df, outcome, f) for f in categorical],
        "continuous": [check_correlation(df, outcome, f) for f in continuous],
        "predictability": predictability_check(
            df, outcome, ["gender", "category", "age", "unit_price"]
        ),
    }

    # Is the assortment structured? In a real catalogue, product category and
    # price are strongly dependent -- electronics cost more than beauty items.
    # Independence here means the "products" were labelled at random too.
    results["assortment"] = check_independence(df, "category", "price_tier")

    all_independent = (
        all(r["independent"] for r in results["categorical"])
        and all(r["independent"] for r in results["continuous"])
        and not results["predictability"]["beats_mean"]
    )

    results["verdict"] = {
        "outcome_is_uniform": results["uniformity"]["consistent_with_uniform"],
        "outcome_independent_of_all_covariates": bool(all_independent),
        "assortment_is_structured": not results["assortment"]["independent"],
        "supports_causal_analysis": bool(not all_independent),
    }
    return results
