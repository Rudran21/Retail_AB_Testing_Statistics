"""
Tests for the power, economics, and simulation modules.

The economics tests are the most valuable ones here: the break-even formula is
derived algebraically in `economics.py`, so it can be verified against an
independent numerical calculation of profit rather than against itself.
"""

import numpy as np
import pytest

from src.economics import breakeven_lift, decide, promo_pnl
from src.power import (
    mde_relative,
    mde_standardised,
    n_for_lift,
    power_for_lift,
)
from src.simulation import (
    apply_lift,
    assign_arms,
    cuped_adjust,
    simulate_experiments,
    simulate_peeking,
    srm_check,
)


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------

class TestPower:
    def test_mde_shrinks_with_sample_size(self):
        """More data must always let you detect smaller effects."""
        sizes = [100, 500, 2_000, 10_000]
        mdes = [mde_standardised(n) for n in sizes]
        assert all(a > b for a, b in zip(mdes, mdes[1:]))

    def test_mde_matches_normal_approximation(self):
        """
        Check against the closed form d = (z_(1-a/2) + z_power) * sqrt(2/n).

        The exact solution uses the non-central t, so the two differ slightly,
        but at n = 1000 they should agree to within a few percent. A large gap
        would mean the solver is being handed the wrong arguments.
        """
        from scipy.stats import norm

        n = 1_000
        approx = (norm.ppf(0.975) + norm.ppf(0.80)) * np.sqrt(2 / n)
        assert mde_standardised(n) == pytest.approx(approx, rel=0.02)

    def test_round_trip_n_and_power(self):
        """
        Solving for n at 80% power, then solving for power at that n, must
        return 80%. This catches inconsistent argument passing between the two
        entry points.
        """
        n = n_for_lift(0.05, baseline_mean=2.5, baseline_sd=1.13, power=0.80)
        recovered = power_for_lift(n, 0.05, baseline_mean=2.5, baseline_sd=1.13)
        assert recovered == pytest.approx(0.80, abs=0.01)

    def test_power_rises_with_effect_size(self):
        powers = [
            power_for_lift(500, lift, 2.5, 1.13) for lift in (0.01, 0.03, 0.05, 0.10)
        ]
        assert all(a < b for a, b in zip(powers, powers[1:]))

    def test_power_at_zero_effect_equals_alpha(self):
        """
        With no true effect, the rejection rate is the false positive rate.

        This is the conceptual link between power analysis and the null
        calibration study, and it should hold exactly by definition.
        """
        assert power_for_lift(500, 0.0, 2.5, 1.13, alpha=0.05) == pytest.approx(0.05)

    def test_smaller_lifts_need_more_data(self):
        sizes = [n_for_lift(lift, 2.5, 1.13) for lift in (0.10, 0.05, 0.03, 0.01)]
        assert all(a < b for a, b in zip(sizes, sizes[1:]))

    def test_sample_size_scales_as_inverse_square(self):
        """
        Halving the detectable effect should roughly quadruple the sample size.

        This inverse-square relationship is the single most useful intuition in
        experiment planning, and it is worth pinning down in a test.
        """
        n_big = n_for_lift(0.10, 2.5, 1.13)
        n_small = n_for_lift(0.05, 2.5, 1.13)
        assert n_small / n_big == pytest.approx(4.0, rel=0.05)

    def test_mde_relative_is_self_consistent(self):
        """MDE reported as a relative lift must round-trip back to ~80% power."""
        result = mde_relative(500, baseline_mean=2.5, baseline_sd=1.13)
        recovered = power_for_lift(500, result["relative"], 2.5, 1.13)
        assert recovered == pytest.approx(0.80, abs=0.01)


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------

class TestBreakevenLift:
    def test_textbook_case(self):
        """
        A 10% discount at a 40% margin needs a 33.3% volume lift.

        L* = d / (m - d) = 0.10 / 0.30 = 0.3333
        """
        assert breakeven_lift(0.10, 0.40) == pytest.approx(1 / 3)

    def test_verified_against_numerical_profit(self):
        """
        Independent check: compute profit directly at the break-even lift and
        confirm it equals baseline profit.

        This validates the algebra in the docstring rather than trusting it.
        """
        price, margin, discount, units = 100.0, 0.40, 0.15, 1_000.0
        lift = breakeven_lift(discount, margin)

        baseline_profit = units * price * margin
        promo_profit = units * (1 + lift) * (price * (1 - discount) - price * (1 - margin))
        assert promo_profit == pytest.approx(baseline_profit)

    def test_zero_discount_needs_zero_lift(self):
        assert breakeven_lift(0.0, 0.40) == pytest.approx(0.0)

    def test_deeper_discounts_need_more_lift(self):
        lifts = [breakeven_lift(d, 0.50) for d in (0.05, 0.10, 0.20, 0.30)]
        assert all(a < b for a, b in zip(lifts, lifts[1:]))

    def test_discount_at_margin_is_impossible(self):
        """Selling at cost can never break even, at any volume."""
        assert breakeven_lift(0.40, 0.40) == float("inf")
        assert breakeven_lift(0.50, 0.40) == float("inf")

    def test_independent_of_price_and_volume(self):
        """
        Break-even lift depends only on margin and discount depth.

        Worth asserting because it is counterintuitive and it is the reason the
        threshold can be computed before the experiment runs.
        """
        a = promo_pnl(1_000, 50.0, 0.30, 0.10, 0.40)
        b = promo_pnl(50_000, 900.0, 0.30, 0.10, 0.40)
        assert a.breakeven_lift == pytest.approx(b.breakeven_lift)

    def test_rejects_invalid_inputs(self):
        with pytest.raises(ValueError):
            breakeven_lift(-0.1, 0.4)
        with pytest.raises(ValueError):
            breakeven_lift(0.1, 1.5)


class TestPromoPnL:
    def test_lift_above_breakeven_is_profitable(self):
        result = promo_pnl(1_000, 100.0, observed_lift=0.50, discount_rate=0.10)
        assert result.profitable
        assert result.incremental_profit > 0

    def test_lift_below_breakeven_loses_money(self):
        """
        The case that matters: a real, positive lift that still destroys profit.

        A 10% lift looks like a win on a dashboard. At a 10% discount and 40%
        margin it needs 33%, so it is a loss.
        """
        result = promo_pnl(1_000, 100.0, observed_lift=0.10, discount_rate=0.10)
        assert not result.profitable
        assert result.incremental_profit < 0

    def test_exact_breakeven_is_flat(self):
        lift = breakeven_lift(0.10, 0.40)
        result = promo_pnl(1_000, 100.0, observed_lift=lift, discount_rate=0.10)
        assert result.incremental_profit == pytest.approx(0.0, abs=1e-6)

    def test_no_promo_no_change(self):
        result = promo_pnl(1_000, 100.0, observed_lift=0.0, discount_rate=0.0)
        assert result.incremental_profit == pytest.approx(0.0)


class TestDecision:
    def test_ship_when_interval_clears_breakeven(self):
        result = decide(rel_ci_low=0.40, rel_ci_high=0.60, discount_rate=0.10)
        assert result["decision"] == "SHIP"

    def test_no_ship_when_interval_below_breakeven(self):
        result = decide(rel_ci_low=-0.02, rel_ci_high=0.05, discount_rate=0.10)
        assert result["decision"] == "DO NOT SHIP"

    def test_inconclusive_when_straddling(self):
        """
        An interval spanning break-even is a real, reportable outcome.

        Collapsing it to ship or no-ship is exactly the overclaiming this
        project exists to avoid.
        """
        result = decide(rel_ci_low=0.10, rel_ci_high=0.60, discount_rate=0.10)
        assert result["decision"] == "INCONCLUSIVE"

    def test_impossible_discount_always_rejected(self):
        result = decide(rel_ci_low=1.0, rel_ci_high=5.0, discount_rate=0.50, margin_rate=0.40)
        assert result["decision"] == "DO NOT SHIP"


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

class TestAssignment:
    def test_produces_only_valid_arms(self):
        rng = np.random.default_rng(0)
        assert set(np.unique(assign_arms(1_000, rng))) <= {0, 1}

    def test_split_is_approximately_correct(self):
        rng = np.random.default_rng(0)
        assert assign_arms(100_000, rng, split=0.3).mean() == pytest.approx(0.3, abs=0.01)

    def test_srm_passes_on_fair_split(self):
        assert not srm_check(4_985, 5_015)["srm_detected"]

    def test_srm_fires_on_broken_split(self):
        """A 55/45 split on 10,000 units is far outside chance and must flag."""
        assert srm_check(5_500, 4_500)["srm_detected"]


class TestApplyLift:
    def test_count_mode_preserves_integers(self):
        rng = np.random.default_rng(0)
        values = rng.integers(1, 5, 1_000).astype(float)
        out = apply_lift(values, 0.10, rng, mode="count")
        assert np.all(out == out.astype(int))

    def test_count_mode_achieves_target_lift(self):
        rng = np.random.default_rng(0)
        values = rng.integers(1, 5, 200_000).astype(float)
        out = apply_lift(values, 0.10, rng, mode="count")
        assert out.mean() / values.mean() - 1 == pytest.approx(0.10, abs=0.01)

    def test_multiplicative_mode_is_exact(self):
        rng = np.random.default_rng(0)
        values = np.array([1.0, 2.0, 3.0, 4.0])
        out = apply_lift(values, 0.25, rng, mode="multiplicative")
        assert out.mean() / values.mean() - 1 == pytest.approx(0.25)

    def test_shift_mode_preserves_variance(self):
        rng = np.random.default_rng(0)
        values = rng.normal(10, 3, 5_000)
        out = apply_lift(values, 0.10, rng, mode="shift")
        assert out.var() == pytest.approx(values.var())

    def test_zero_lift_is_identity(self):
        rng = np.random.default_rng(0)
        values = np.array([1.0, 2.0, 3.0])
        assert np.array_equal(apply_lift(values, 0.0, rng), values)

    def test_rejects_impossible_count_lift(self):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError):
            apply_lift(np.array([3.0, 4.0]), 0.9, rng, mode="count")


class TestCalibration:
    """
    The central claim of the project: under a true null, a correctly specified
    pipeline rejects at exactly alpha. These tests verify that claim rather than
    asserting it.
    """

    def test_false_positive_rate_equals_alpha(self):
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 1_000).astype(float)
        result = simulate_experiments(outcome, n_sims=3_000, rel_lift=0.0, seed=1)
        assert result["reject_rate"] == pytest.approx(0.05, abs=0.012)

    def test_null_pvalues_are_uniform(self):
        """
        The sharper check: under the null the entire p-value distribution is
        uniform, not merely 5% below 0.05.
        """
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 1_000).astype(float)
        result = simulate_experiments(outcome, n_sims=3_000, rel_lift=0.0, seed=2)
        assert result["ks_uniform_p"] > 0.01

    def test_power_rises_with_true_effect(self):
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 4_000).astype(float)
        low = simulate_experiments(outcome, n_sims=600, rel_lift=0.02, seed=3)
        high = simulate_experiments(outcome, n_sims=600, rel_lift=0.15, seed=4)
        assert high["reject_rate"] > low["reject_rate"]

    def test_simulation_recovers_injected_lift(self):
        """The mean estimated lift should be close to the lift we injected."""
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 2_000).astype(float)
        result = simulate_experiments(outcome, n_sims=800, rel_lift=0.10, seed=5)
        assert result["mean_observed_lift"] == pytest.approx(0.10, abs=0.02)

    def test_reproducible(self):
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 500).astype(float)
        a = simulate_experiments(outcome, n_sims=200, seed=11)
        b = simulate_experiments(outcome, n_sims=200, seed=11)
        assert a["reject_rate"] == b["reject_rate"]


class TestPeeking:
    def test_peeking_inflates_false_positives(self):
        """
        The headline result: repeated looks break a calibrated test.

        Ten interim analyses should push the false positive rate well above the
        nominal 5%.
        """
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 2_000).astype(float)
        result = simulate_peeking(outcome, n_sims=800, n_looks=10, seed=6)
        assert result["fpr_with_peeking"] > result["fpr_single_look"]
        assert result["fpr_with_peeking"] > 0.10

    def test_single_look_stays_calibrated(self):
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 2_000).astype(float)
        result = simulate_peeking(outcome, n_sims=800, n_looks=10, seed=7)
        assert result["fpr_single_look"] == pytest.approx(0.05, abs=0.025)

    def test_more_looks_means_more_false_positives(self):
        rng = np.random.default_rng(0)
        outcome = rng.integers(1, 5, 2_000).astype(float)
        few = simulate_peeking(outcome, n_sims=600, n_looks=2, seed=8)
        many = simulate_peeking(outcome, n_sims=600, n_looks=20, seed=8)
        assert many["fpr_with_peeking"] > few["fpr_with_peeking"]


class TestCUPED:
    def test_reduces_variance(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 5_000)
        y = 0.8 * x + rng.normal(0, 0.6, 5_000)
        result = cuped_adjust(y, x)
        assert result["var_after"] < result["var_before"]

    def test_matches_theoretical_reduction(self):
        """
        Variance reduction should equal rho squared.

        This is the theoretical guarantee behind CUPED, and confirming it
        numerically is how you know the implementation is right.
        """
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 20_000)
        y = 0.7 * x + rng.normal(0, 0.7, 20_000)
        result = cuped_adjust(y, x)
        assert result["variance_reduction"] == pytest.approx(
            result["theoretical_reduction"], abs=0.01
        )

    def test_no_reduction_for_uncorrelated_covariate(self):
        """An unrelated covariate must not help -- and must not hurt."""
        rng = np.random.default_rng(0)
        y = rng.normal(0, 1, 10_000)
        x = rng.normal(0, 1, 10_000)
        assert cuped_adjust(y, x)["variance_reduction"] == pytest.approx(0.0, abs=0.01)

    def test_preserves_mean(self):
        """
        CUPED must not shift the estimate, only tighten it.

        If the adjustment moved the mean it would bias the treatment effect,
        defeating the purpose.
        """
        rng = np.random.default_rng(0)
        x = rng.normal(5, 2, 5_000)
        y = 0.6 * x + rng.normal(10, 1, 5_000)
        result = cuped_adjust(y, x)
        assert result["y_adjusted"].mean() == pytest.approx(y.mean(), abs=1e-9)
