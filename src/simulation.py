"""
Monte Carlo machinery for validating an experimental pipeline before trusting it.

The organising idea: you cannot tell whether an analysis pipeline works by
running it once on real data, because you never learn the right answer. You can
tell by running it many times on data where you *do* know the right answer.

Two calibration checks matter, and they are complementary:

  Null calibration -- when there is genuinely no effect, does the pipeline
  reject the null exactly 5% of the time? If it rejects more often, every
  "significant" result it produces is suspect.

  Power recovery -- when an effect of known size is present, how often does the
  pipeline find it? This is what a null result means, quantified.

The peeking simulation covers the most common way real experiments break: a
pipeline that is perfectly calibrated when analysed once becomes badly
miscalibrated when analysed repeatedly as data accumulates.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .config import ALPHA, SEED


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

def assign_arms(n: int, rng: np.random.Generator, split: float = 0.5) -> np.ndarray:
    """
    Randomly assign n units to control (0) or treatment (1).

    Uses Bernoulli assignment rather than a fixed-size split, matching how a
    real online experiment assigns traffic as it arrives. Arm sizes therefore
    vary slightly between runs, which is exactly why the SRM check below exists.
    """
    return (rng.random(n) < split).astype(int)


def srm_check(n_control: int, n_treatment: int, split: float = 0.5) -> dict:
    """
    Sample Ratio Mismatch check.

    If the arm sizes deviate from the intended split by more than chance, the
    randomisation itself is broken -- a bucketing bug, a redirect that drops
    users, a filter applied to one arm only. When SRM fires, the experiment
    result is not merely noisy but invalid, and no amount of downstream
    statistical care can repair it. This is the first thing to check on any real
    test and it is almost always omitted from tutorials.
    """
    total = n_control + n_treatment
    expected = np.array([total * (1 - split), total * split])
    observed = np.array([n_control, n_treatment])

    chi2, p = stats.chisquare(observed, expected)
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "observed_split": float(n_treatment / total),
        "expected_split": float(split),
        "chi2": float(chi2),
        "p_value": float(p),
        "srm_detected": bool(p < 0.001),  # conventional threshold, deliberately strict
    }


# ---------------------------------------------------------------------------
# Applying a known effect
# ---------------------------------------------------------------------------

def apply_lift(
    values: np.ndarray, rel_lift: float, rng: np.random.Generator, mode: str = "count"
) -> np.ndarray:
    """
    Inject a known relative lift into a sample, so it can be recovered later.

    Three modes, because the right way to add an effect depends on the metric:

      "count"          adds Bernoulli(mean * lift) increments. Keeps values as
                       integers, which suits a units-per-order metric where
                       fractional outcomes are meaningless.
      "multiplicative" scales every value by (1 + lift). Natural for revenue,
                       where a promotion plausibly scales spend.
      "shift"          adds a constant mean * lift to every value. Leaves
                       variance untouched, matching the textbook location-shift
                       model the t-test is derived under.

    All three produce the same expected mean lift; they differ in what they do
    to the variance, which is why power differs between them.
    """
    values = np.asarray(values, dtype=float)
    if rel_lift == 0:
        return values.copy()

    if mode == "count":
        increment_prob = values.mean() * rel_lift
        if not 0 <= increment_prob <= 1:
            raise ValueError(
                f"count mode needs mean*lift in [0, 1]; got {increment_prob:.3f}. "
                "Use 'multiplicative' for larger lifts."
            )
        return values + rng.binomial(1, increment_prob, size=values.size)

    if mode == "multiplicative":
        return values * (1 + rel_lift)

    if mode == "shift":
        return values + values.mean() * rel_lift

    raise ValueError(f"unknown mode: {mode!r}")


# ---------------------------------------------------------------------------
# Calibration studies
# ---------------------------------------------------------------------------

def simulate_experiments(
    outcome,
    n_sims: int = 2_000,
    rel_lift: float = 0.0,
    alpha: float = ALPHA,
    split: float = 0.5,
    mode: str = "count",
    seed: int = SEED,
) -> dict:
    """
    Repeatedly run the full assign-then-test pipeline and record every p-value.

    With rel_lift = 0 this measures the false positive rate, which should come
    out at alpha. With rel_lift > 0 it measures power. The same function does
    both, which is the point: a pipeline you trust must be correct under both
    conditions, and testing only one of them is how miscalibrated pipelines
    survive.

    Sampling is with replacement from the observed outcome distribution, so the
    simulated data inherits the real metric's shape -- its discreteness, bounds,
    and skew -- without assuming a parametric family for it.
    """
    outcome = np.asarray(outcome, dtype=float)
    n = outcome.size
    rng = np.random.default_rng(seed)

    p_values = np.empty(n_sims)
    lifts = np.empty(n_sims)

    for i in range(n_sims):
        sample = rng.choice(outcome, size=n, replace=True)
        arms = assign_arms(n, rng, split)

        control = sample[arms == 0]
        treatment = sample[arms == 1]
        if control.size < 2 or treatment.size < 2:
            p_values[i], lifts[i] = np.nan, np.nan
            continue

        treatment = apply_lift(treatment, rel_lift, rng, mode=mode)

        # Welch's t-test, inlined to keep the simulation loop fast.
        _, p = stats.ttest_ind(treatment, control, equal_var=False)
        p_values[i] = p
        lifts[i] = treatment.mean() / control.mean() - 1

    valid = ~np.isnan(p_values)
    p_valid = p_values[valid]
    reject_rate = float((p_valid < alpha).mean())

    # Under a true null, p-values are uniform on [0, 1]. A KS test against the
    # uniform is a sharper calibration check than the rejection rate alone,
    # because it uses the whole distribution rather than one threshold.
    ks_p = float(stats.kstest(p_valid, "uniform").pvalue) if rel_lift == 0 else float("nan")

    return {
        "n_sims": int(valid.sum()),
        "rel_lift": float(rel_lift),
        "alpha": float(alpha),
        "reject_rate": reject_rate,
        "interpretation": "false positive rate" if rel_lift == 0 else "power",
        "ks_uniform_p": ks_p,
        "mean_observed_lift": float(np.nanmean(lifts)),
        "p_values": p_valid,
    }


def simulate_peeking(
    outcome,
    n_sims: int = 2_000,
    n_looks: int = 10,
    alpha: float = ALPHA,
    rel_lift: float = 0.0,
    seed: int = SEED,
) -> dict:
    """
    Quantify the cost of checking results repeatedly and stopping at the first win.

    An experiment analysed once at alpha = 0.05 has a 5% false positive rate. The
    same experiment checked ten times as data accumulates, stopped the moment
    p drops below 0.05, has a false positive rate several times higher -- each
    look is another chance to catch a random dip.

    This is not an exotic failure mode. It is the default behaviour of anyone
    with access to a live dashboard, and it is why sequential testing methods
    (alpha spending, always-valid inference) exist.
    """
    outcome = np.asarray(outcome, dtype=float)
    n = outcome.size
    rng = np.random.default_rng(seed)

    # Interim analysis points, evenly spaced through the data collection period.
    checkpoints = np.linspace(n // n_looks, n, n_looks).astype(int)

    stopped_early = 0
    final_only = 0

    for _ in range(n_sims):
        sample = rng.choice(outcome, size=n, replace=True)
        arms = assign_arms(n, rng)
        treated = apply_lift(sample, rel_lift, rng, mode="count")
        values = np.where(arms == 1, treated, sample)

        hit = False
        for cutoff in checkpoints:
            c = values[:cutoff][arms[:cutoff] == 0]
            t = values[:cutoff][arms[:cutoff] == 1]
            if c.size < 2 or t.size < 2:
                continue
            _, p = stats.ttest_ind(t, c, equal_var=False)
            if p < alpha:
                hit = True
                break
        stopped_early += hit

        # The correctly-run comparison: one analysis, at the end.
        c = values[arms == 0]
        t = values[arms == 1]
        _, p_final = stats.ttest_ind(t, c, equal_var=False)
        final_only += p_final < alpha

    return {
        "n_sims": int(n_sims),
        "n_looks": int(n_looks),
        "alpha": float(alpha),
        "fpr_with_peeking": float(stopped_early / n_sims),
        "fpr_single_look": float(final_only / n_sims),
        "inflation_factor": float((stopped_early / n_sims) / max(final_only / n_sims, 1e-9)),
    }


# ---------------------------------------------------------------------------
# Variance reduction
# ---------------------------------------------------------------------------

def cuped_adjust(y, x) -> dict:
    """
    CUPED variance reduction using a pre-experiment covariate.

    The idea: if a covariate X measured *before* the experiment correlates with
    the outcome Y, then much of Y's variance is predictable and has nothing to
    do with the treatment. Subtracting the predictable part leaves a cleaner
    signal.

        Y_adjusted = Y - theta * (X - E[X]),    theta = Cov(Y, X) / Var(X)

    The adjustment is unbiased because X is fixed before assignment, so it
    cannot be affected by the treatment. Variance falls by a factor of
    (1 - rho^2), which translates directly into needing (1 - rho^2) times the
    sample size for the same power. At rho = 0.7 that is roughly half the users,
    which on a real platform is weeks of calendar time.

    This dataset has one row per customer and no pre-period, so there is no real
    covariate to use -- the demonstration in notebook 05 constructs a synthetic
    one with known correlation to show the mechanism and verify the theoretical
    variance reduction holds.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    var_x = x.var(ddof=1)
    theta = np.cov(y, x, ddof=1)[0, 1] / var_x if var_x > 0 else 0.0
    y_adj = y - theta * (x - x.mean())

    rho = float(np.corrcoef(y, x)[0, 1])
    return {
        "y_adjusted": y_adj,
        "theta": float(theta),
        "correlation": rho,
        "var_before": float(y.var(ddof=1)),
        "var_after": float(y_adj.var(ddof=1)),
        "variance_reduction": float(1 - y_adj.var(ddof=1) / y.var(ddof=1)),
        "theoretical_reduction": float(rho**2),
    }
