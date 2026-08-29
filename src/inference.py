"""
Hypothesis tests and effect sizes for two-arm and multi-arm comparisons.

Design choices worth stating, because they differ from the defaults most
tutorials use:

1. Welch's t-test is the default, always. The common pattern of running
   Levene's test first and then choosing between pooled and Welch inflates the
   Type I error rate, because the choice of test becomes data-dependent. Welch
   costs almost nothing in power when variances happen to be equal, so there is
   no reason to run the pre-test at all.

2. Every comparison returns a confidence interval on the difference, not only a
   p-value. "We can rule out lifts above 8%" is a statement a business can act
   on; "p = 0.72" is not.

3. Normality of the raw outcome is never tested. It is not the assumption. The
   assumption is approximate normality of the *sampling distribution of the
   mean*, which the CLT delivers at the sample sizes used here. Running
   Shapiro-Wilk on a bounded integer outcome tests the wrong thing and, at large
   n, rejects for deviations far too small to matter.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    """Outcome of a two-arm comparison, in absolute and relative terms."""

    n_control: int
    n_treatment: int
    mean_control: float
    mean_treatment: float
    abs_diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    rel_ci_low: float
    rel_ci_high: float
    statistic: float
    p_value: float
    dof: float
    method: str

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"{self.method}\n"
            f"  control   n={self.n_control:>6,}  mean={self.mean_control:.4f}\n"
            f"  treatment n={self.n_treatment:>6,}  mean={self.mean_treatment:.4f}\n"
            f"  difference {self.abs_diff:+.4f} "
            f"(95% CI {self.ci_low:+.4f} to {self.ci_high:+.4f})\n"
            f"  relative   {self.rel_lift:+.2%} "
            f"(95% CI {self.rel_ci_low:+.2%} to {self.rel_ci_high:+.2%})\n"
            f"  p = {self.p_value:.4f}"
        )


def welch_ttest(control, treatment, alpha: float = 0.05) -> TestResult:
    """
    Welch's unequal-variance t-test with a confidence interval on the difference.

    The interval uses the Welch-Satterthwaite degrees of freedom, matching the
    test itself, so the interval and the p-value can never disagree about
    significance.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = c.size, t.size
    if n_c < 2 or n_t < 2:
        raise ValueError("each arm needs at least two observations")

    m_c, m_t = c.mean(), t.mean()
    v_c, v_t = c.var(ddof=1), t.var(ddof=1)

    se = np.sqrt(v_c / n_c + v_t / n_t)
    diff = m_t - m_c

    # Welch-Satterthwaite degrees of freedom.
    dof = (v_c / n_c + v_t / n_t) ** 2 / (
        (v_c / n_c) ** 2 / (n_c - 1) + (v_t / n_t) ** 2 / (n_t - 1)
    )

    statistic = diff / se if se > 0 else 0.0
    p_value = 2 * stats.t.sf(abs(statistic), dof)

    crit = stats.t.ppf(1 - alpha / 2, dof)
    lo, hi = diff - crit * se, diff + crit * se

    # Relative lift, expressed against the control mean. Undefined if control
    # sits at zero, which cannot happen for these metrics but is guarded anyway.
    if m_c != 0:
        rel, rel_lo, rel_hi = diff / m_c, lo / m_c, hi / m_c
    else:
        rel = rel_lo = rel_hi = np.nan

    return TestResult(
        n_control=n_c,
        n_treatment=n_t,
        mean_control=float(m_c),
        mean_treatment=float(m_t),
        abs_diff=float(diff),
        rel_lift=float(rel),
        ci_low=float(lo),
        ci_high=float(hi),
        rel_ci_low=float(rel_lo),
        rel_ci_high=float(rel_hi),
        statistic=float(statistic),
        p_value=float(p_value),
        dof=float(dof),
        method="Welch's two-sample t-test",
    )


def cohens_d(control, treatment) -> float:
    """
    Standardised mean difference using the pooled standard deviation.

    Uses the sample standard deviation (ddof=1) in the pooling, which is the
    standard definition. Sign convention: positive means treatment exceeds
    control.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = c.size, t.size

    pooled_var = ((n_c - 1) * c.var(ddof=1) + (n_t - 1) * t.var(ddof=1)) / (n_c + n_t - 2)
    pooled_sd = np.sqrt(pooled_var)
    return float((t.mean() - c.mean()) / pooled_sd) if pooled_sd > 0 else 0.0


def hedges_g(control, treatment) -> float:
    """
    Cohen's d with the small-sample bias correction.

    Cohen's d overstates the effect in small samples; the correction factor
    J = 1 - 3 / (4(n1 + n2) - 9) removes most of that bias. At n = 500 per arm
    the correction is negligible, but reporting g signals awareness of the issue.
    """
    n = np.asarray(control).size + np.asarray(treatment).size
    correction = 1 - 3 / (4 * n - 9)
    return cohens_d(control, treatment) * correction


def bootstrap_diff_ci(
    control,
    treatment,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> dict:
    """
    Percentile bootstrap confidence interval for the difference in means.

    Makes no distributional assumption at all, which matters for skewed metrics
    like revenue where the t-interval can be noticeably off in the tails. Used
    here as a robustness check against the parametric interval.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)

    # Vectorised resampling: draw all bootstrap indices at once.
    c_boot = rng.choice(c, size=(n_boot, c.size), replace=True).mean(axis=1)
    t_boot = rng.choice(t, size=(n_boot, t.size), replace=True).mean(axis=1)
    diffs = t_boot - c_boot

    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {
        "abs_diff": float(t.mean() - c.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": n_boot,
        "method": f"percentile bootstrap ({n_boot:,} resamples)",
    }


def mann_whitney(control, treatment) -> dict:
    """
    Mann-Whitney U test, reported as a robustness check rather than a default.

    Note that it tests stochastic dominance, not equality of means, so a
    significant U with a null t-test is not a contradiction. Reported alongside
    the rank-biserial correlation as an effect size.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    u, p = stats.mannwhitneyu(t, c, alternative="two-sided")

    # Rank-biserial correlation: a bounded [-1, 1] effect size for U.
    rank_biserial = 2 * u / (c.size * t.size) - 1

    return {
        "statistic": float(u),
        "p_value": float(p),
        "rank_biserial": float(rank_biserial),
        "method": "Mann-Whitney U (two-sided)",
    }


def poisson_lift(control, treatment) -> dict:
    """
    Multiplicative lift for a count outcome via a Poisson GLM with a log link.

    A count bounded in {1, 2, 3, 4} is not normally distributed, and the right
    model for counts is a count model. The log link makes the treatment
    coefficient a direct estimate of the multiplicative lift, so exp(beta) - 1
    is the relative lift with a confidence interval that respects the count
    structure.

    Uses robust (HC1) standard errors, since the equidispersion assumption of
    the Poisson model rarely holds exactly on real data.
    """
    import statsmodels.api as sm

    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)

    y = np.concatenate([c, t])
    treat = np.concatenate([np.zeros(c.size), np.ones(t.size)])
    X = sm.add_constant(treat.reshape(-1, 1), has_constant="add")

    model = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="HC1")
    beta = model.params[1]
    ci_lo, ci_hi = model.conf_int()[1]

    return {
        "rel_lift": float(np.exp(beta) - 1),
        "rel_ci_low": float(np.exp(ci_lo) - 1),
        "rel_ci_high": float(np.exp(ci_hi) - 1),
        "p_value": float(model.pvalues[1]),
        "method": "Poisson GLM, log link, HC1 robust SE",
    }


def eta_squared(*groups) -> float:
    """
    Proportion of total variance explained by group membership.

    Eta squared is biased upward: it is a description of the sample, and its
    expectation exceeds the population value even when no effect exists. Prefer
    `omega_squared` when reporting.
    """
    arrays = [np.asarray(g, dtype=float) for g in groups]
    everything = np.concatenate(arrays)
    grand_mean = everything.mean()

    ss_between = sum(a.size * (a.mean() - grand_mean) ** 2 for a in arrays)
    ss_total = ((everything - grand_mean) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def omega_squared(*groups) -> float:
    """
    Bias-corrected proportion of variance explained.

    Unlike eta squared, omega squared can go negative, and does so routinely
    when the true effect is zero. That is a feature: a negative value is a clear
    signal that group membership explains nothing.
    """
    arrays = [np.asarray(g, dtype=float) for g in groups]
    everything = np.concatenate(arrays)
    n_total, k = everything.size, len(arrays)
    grand_mean = everything.mean()

    ss_between = sum(a.size * (a.mean() - grand_mean) ** 2 for a in arrays)
    ss_total = ((everything - grand_mean) ** 2).sum()
    ss_within = ss_total - ss_between
    ms_within = ss_within / (n_total - k)

    denom = ss_total + ms_within
    return float((ss_between - (k - 1) * ms_within) / denom) if denom > 0 else 0.0


def anova(*groups) -> dict:
    """One-way ANOVA reported with both a biased and an unbiased effect size."""
    arrays = [np.asarray(g, dtype=float) for g in groups]
    f_stat, p_value = stats.f_oneway(*arrays)
    return {
        "statistic": float(f_stat),
        "p_value": float(p_value),
        "eta_squared": eta_squared(*arrays),
        "omega_squared": omega_squared(*arrays),
        "k_groups": len(arrays),
        "method": "one-way ANOVA",
    }
