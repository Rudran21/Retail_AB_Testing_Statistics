"""
Tests for the inference module.

The approach throughout: validate against an independent implementation
(scipy, statsmodels) or against a value derivable by hand, never against
whatever the function happened to return when it was written. A test that
asserts a function's own output is a regression test, not a correctness test.
"""

import numpy as np
import pytest
from scipy import stats

from src.inference import (
    anova,
    bootstrap_diff_ci,
    cohens_d,
    eta_squared,
    hedges_g,
    mann_whitney,
    omega_squared,
    poisson_lift,
    welch_ttest,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def two_samples(rng):
    control = rng.normal(100, 15, 400)
    treatment = rng.normal(105, 15, 400)
    return control, treatment


class TestWelchTTest:
    def test_matches_scipy(self, two_samples):
        """Our statistic and p-value must agree with scipy's implementation."""
        control, treatment = two_samples
        result = welch_ttest(control, treatment)

        expected_t, expected_p = stats.ttest_ind(treatment, control, equal_var=False)
        assert result.statistic == pytest.approx(expected_t, rel=1e-10)
        assert result.p_value == pytest.approx(expected_p, rel=1e-10)

    def test_dof_matches_scipy(self, two_samples):
        """Welch-Satterthwaite dof must match scipy's internal calculation."""
        control, treatment = two_samples
        result = welch_ttest(control, treatment)
        scipy_result = stats.ttest_ind(treatment, control, equal_var=False)
        assert result.dof == pytest.approx(scipy_result.df, rel=1e-10)

    def test_ci_and_pvalue_agree(self, two_samples):
        """
        A CI excluding zero must accompany p < alpha, and vice versa.

        These are two views of the same computation, so any disagreement means
        the interval was built with different dof or a different SE than the
        test -- a classic and silent bug.
        """
        control, treatment = two_samples
        result = welch_ttest(control, treatment, alpha=0.05)
        ci_excludes_zero = result.ci_low > 0 or result.ci_high < 0
        assert ci_excludes_zero == (result.p_value < 0.05)

    def test_ci_contains_point_estimate(self, two_samples):
        control, treatment = two_samples
        result = welch_ttest(control, treatment)
        assert result.ci_low < result.abs_diff < result.ci_high

    def test_recovers_known_difference(self, rng):
        """With a large sample, the CI should cover the true difference."""
        control = rng.normal(50, 10, 20_000)
        treatment = rng.normal(55, 10, 20_000)
        result = welch_ttest(control, treatment)
        assert result.ci_low < 5.0 < result.ci_high

    def test_sign_convention(self, two_samples):
        """Positive difference means treatment exceeded control."""
        control, treatment = two_samples
        result = welch_ttest(control, treatment)
        assert result.abs_diff == pytest.approx(treatment.mean() - control.mean())
        assert result.abs_diff > 0

    def test_relative_lift(self, two_samples):
        control, treatment = two_samples
        result = welch_ttest(control, treatment)
        expected = (treatment.mean() - control.mean()) / control.mean()
        assert result.rel_lift == pytest.approx(expected)

    def test_wider_alpha_gives_narrower_interval(self, two_samples):
        control, treatment = two_samples
        tight = welch_ttest(control, treatment, alpha=0.01)
        loose = welch_ttest(control, treatment, alpha=0.10)
        assert (loose.ci_high - loose.ci_low) < (tight.ci_high - tight.ci_low)

    def test_rejects_tiny_samples(self):
        with pytest.raises(ValueError):
            welch_ttest([1.0], [2.0, 3.0])


class TestEffectSizes:
    def test_cohens_d_known_value(self):
        """
        Hand-computable case: means differ by exactly one pooled SD.

        Two groups with equal variance, means 10 and 11, pooled SD 1.0 gives
        d = 1.0 exactly.
        """
        control = np.array([9.0, 10.0, 11.0])   # mean 10, var 1.0 (ddof=1)
        treatment = np.array([10.0, 11.0, 12.0])  # mean 11, var 1.0 (ddof=1)
        assert cohens_d(control, treatment) == pytest.approx(1.0)

    def test_cohens_d_zero_for_identical(self, rng):
        sample = rng.normal(0, 1, 100)
        assert cohens_d(sample, sample) == pytest.approx(0.0, abs=1e-12)

    def test_cohens_d_antisymmetric(self, two_samples):
        control, treatment = two_samples
        assert cohens_d(control, treatment) == pytest.approx(
            -cohens_d(treatment, control)
        )

    def test_hedges_g_shrinks_toward_zero(self):
        """The bias correction always reduces magnitude."""
        control = np.array([9.0, 10.0, 11.0])
        treatment = np.array([10.0, 11.0, 12.0])
        assert abs(hedges_g(control, treatment)) < abs(cohens_d(control, treatment))

    def test_hedges_g_converges_to_d(self, rng):
        """At large n the correction becomes negligible."""
        control = rng.normal(0, 1, 5_000)
        treatment = rng.normal(0.3, 1, 5_000)
        assert hedges_g(control, treatment) == pytest.approx(
            cohens_d(control, treatment), rel=1e-3
        )

    def test_eta_squared_bounded(self, rng):
        groups = [rng.normal(0, 1, 60) for _ in range(4)]
        assert 0.0 <= eta_squared(*groups) <= 1.0

    def test_eta_squared_is_one_for_zero_within_variance(self):
        """All variance between groups, none within, means eta squared = 1."""
        assert eta_squared([1.0, 1.0, 1.0], [5.0, 5.0, 5.0]) == pytest.approx(1.0)

    def test_omega_squared_below_eta_squared(self, rng):
        """The bias correction always moves the estimate down."""
        groups = [rng.normal(0, 1, 50) for _ in range(3)]
        assert omega_squared(*groups) < eta_squared(*groups)

    def test_omega_squared_can_be_negative_under_null(self, rng):
        """
        With no real effect, omega squared frequently goes negative.

        This is the property that makes it more honest than eta squared, which
        is bounded below by zero and so always reports some apparent effect.
        """
        negatives = 0
        for seed in range(40):
            r = np.random.default_rng(seed)
            groups = [r.normal(0, 1, 30) for _ in range(3)]
            negatives += omega_squared(*groups) < 0
        assert negatives > 15


class TestANOVA:
    def test_matches_scipy(self, rng):
        groups = [rng.normal(0, 1, 50) for _ in range(3)]
        result = anova(*groups)
        f, p = stats.f_oneway(*groups)
        assert result["statistic"] == pytest.approx(f)
        assert result["p_value"] == pytest.approx(p)

    def test_detects_real_difference(self, rng):
        groups = [rng.normal(m, 1, 200) for m in (0, 1, 2)]
        assert anova(*groups)["p_value"] < 0.001


class TestBootstrap:
    def test_ci_brackets_true_difference(self, rng):
        control = rng.normal(100, 15, 800)
        treatment = rng.normal(108, 15, 800)
        result = bootstrap_diff_ci(control, treatment, n_boot=2_000, seed=1)
        assert result["ci_low"] < 8.0 < result["ci_high"]

    def test_agrees_with_parametric_for_normal_data(self, two_samples):
        """
        On well-behaved data the bootstrap and t-intervals should nearly match.

        Divergence would indicate a bug in one of them, since both are valid
        here. The bootstrap earns its place on skewed metrics, not this one.
        """
        control, treatment = two_samples
        boot = bootstrap_diff_ci(control, treatment, n_boot=5_000, seed=7)
        para = welch_ttest(control, treatment)
        assert boot["ci_low"] == pytest.approx(para.ci_low, abs=0.5)
        assert boot["ci_high"] == pytest.approx(para.ci_high, abs=0.5)

    def test_reproducible_with_seed(self, two_samples):
        control, treatment = two_samples
        a = bootstrap_diff_ci(control, treatment, n_boot=500, seed=99)
        b = bootstrap_diff_ci(control, treatment, n_boot=500, seed=99)
        assert a["ci_low"] == b["ci_low"]


class TestNonParametric:
    def test_mann_whitney_matches_scipy(self, two_samples):
        control, treatment = two_samples
        result = mann_whitney(control, treatment)
        u, p = stats.mannwhitneyu(treatment, control, alternative="two-sided")
        assert result["statistic"] == pytest.approx(u)
        assert result["p_value"] == pytest.approx(p)

    def test_rank_biserial_bounded(self, two_samples):
        control, treatment = two_samples
        assert -1.0 <= mann_whitney(control, treatment)["rank_biserial"] <= 1.0


class TestPoissonGLM:
    def test_recovers_known_multiplicative_lift(self, rng):
        """
        Generate counts with a 20% lift and check the GLM recovers it.

        This is the strongest test of the module: the data-generating process
        is known exactly, so the correct answer is known exactly.
        """
        control = rng.poisson(3.0, 8_000)
        treatment = rng.poisson(3.6, 8_000)  # exactly +20%
        result = poisson_lift(control, treatment)
        assert result["rel_lift"] == pytest.approx(0.20, abs=0.03)
        assert result["rel_ci_low"] < 0.20 < result["rel_ci_high"]

    def test_null_lift_is_not_significant(self, rng):
        control = rng.poisson(3.0, 2_000)
        treatment = rng.poisson(3.0, 2_000)
        assert poisson_lift(control, treatment)["p_value"] > 0.05
