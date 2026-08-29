"""
Power, minimum detectable effect, and sample size planning.

This module answers the question the original analysis never asked: given the
sample we have, what size of effect could we actually have detected?

Without it, a null result is uninterpretable. "No significant difference" from a
well-powered test means the effect is probably small. The same sentence from an
underpowered test means nothing whatsoever -- it is the expected outcome whether
the effect is zero or substantial. Distinguishing the two is the entire value of
a power calculation, and it is why the calculation belongs *before* the
experiment, not after it.
"""

from __future__ import annotations

import numpy as np
from statsmodels.stats.power import TTestIndPower

from .config import ALPHA, POWER

_ANALYSIS = TTestIndPower()


def mde_standardised(
    n_per_arm: int, alpha: float = ALPHA, power: float = POWER, ratio: float = 1.0
) -> float:
    """
    Smallest standardised effect (Cohen's d) detectable at the given power.

    Solved from the non-central t distribution rather than the normal
    approximation, so it stays accurate at small n.
    """
    return float(
        _ANALYSIS.solve_power(
            effect_size=None, nobs1=n_per_arm, alpha=alpha, power=power, ratio=ratio
        )
    )


def mde_relative(
    n_per_arm: int,
    baseline_mean: float,
    baseline_sd: float,
    alpha: float = ALPHA,
    power: float = POWER,
) -> dict:
    """
    Minimum detectable effect expressed in the units a business cares about.

    Cohen's d is unitless and means little to a stakeholder. The same quantity
    as "we could only have detected lifts of 8% or larger" is immediately
    actionable, because a merchandising team knows whether an 8% lift is a
    plausible target for the promotion they are considering.
    """
    d = mde_standardised(n_per_arm, alpha=alpha, power=power)
    absolute = d * baseline_sd
    return {
        "n_per_arm": int(n_per_arm),
        "cohens_d": d,
        "absolute": float(absolute),
        "relative": float(absolute / baseline_mean),
    }


def power_for_lift(
    n_per_arm: int,
    rel_lift: float,
    baseline_mean: float,
    baseline_sd: float,
    alpha: float = ALPHA,
) -> float:
    """Probability of detecting a true relative lift of the given size."""
    d = rel_lift * baseline_mean / baseline_sd
    if d == 0:
        return float(alpha)  # under the null, rejection happens at rate alpha
    return float(
        _ANALYSIS.solve_power(effect_size=abs(d), nobs1=n_per_arm, alpha=alpha, ratio=1.0)
    )


def n_for_lift(
    rel_lift: float,
    baseline_mean: float,
    baseline_sd: float,
    alpha: float = ALPHA,
    power: float = POWER,
) -> int:
    """
    Sample size per arm needed to detect a given relative lift.

    Rounded up, since a fractional observation cannot be collected and rounding
    down would leave the test underpowered.
    """
    d = abs(rel_lift) * baseline_mean / baseline_sd
    if d == 0:
        return int(np.inf)
    n = _ANALYSIS.solve_power(effect_size=d, nobs1=None, alpha=alpha, power=power, ratio=1.0)
    return int(np.ceil(n))


def power_curve(
    lifts,
    n_per_arm: int,
    baseline_mean: float,
    baseline_sd: float,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Power as a function of true lift, for plotting."""
    lifts = np.asarray(lifts, dtype=float)
    powers = np.array(
        [power_for_lift(n_per_arm, l, baseline_mean, baseline_sd, alpha) for l in lifts]
    )
    return lifts, powers


def sample_size_curve(
    lifts,
    baseline_mean: float,
    baseline_sd: float,
    alpha: float = ALPHA,
    power: float = POWER,
) -> tuple[np.ndarray, np.ndarray]:
    """Required sample size per arm as a function of target lift, for plotting."""
    lifts = np.asarray(lifts, dtype=float)
    sizes = np.array(
        [n_for_lift(l, baseline_mean, baseline_sd, alpha, power) for l in lifts]
    )
    return lifts, sizes
