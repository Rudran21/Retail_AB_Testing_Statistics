"""
Promotion economics: turning a measured lift into a profit decision.

The gap this closes is the one that makes most A/B analyses useless to the
business. A discount does not only move the units it creates -- it also gives
away margin on every unit that would have sold anyway. So a promotion can raise
volume, clear its significance test, and still lose money.

The break-even lift is the bridge. It converts a pricing decision into a single
number that the experiment can be designed against, before any data is
collected.

Derivation
----------
Let P be the list price, m the gross margin rate (so unit cost is P(1 - m)),
Q the baseline units, d the discount depth as a fraction of price, and L the
relative volume lift the promotion produces.

    baseline profit   = Q · P · m
    discounted price  = P(1 - d)
    unit margin then  = P(1 - d) - P(1 - m) = P(m - d)
    promoted profit   = Q(1 + L) · P(m - d)

Setting the two equal and cancelling Q·P:

    (1 + L)(m - d) = m   =>   L* = d / (m - d)

Two consequences worth internalising. The break-even lift is independent of both
price and volume -- only margin rate and discount depth matter. And it explodes
as d approaches m: a discount that consumes the entire margin can never pay for
itself at any volume, because every incremental unit is sold at cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GROSS_MARGIN_RATE


def breakeven_lift(discount_rate: float, margin_rate: float = GROSS_MARGIN_RATE) -> float:
    """
    Relative volume lift required for a discount to hold gross profit flat.

    Returns infinity when the discount meets or exceeds the margin rate, since
    no volume can recover a negative unit margin.
    """
    if not 0 <= discount_rate < 1:
        raise ValueError("discount_rate must be in [0, 1)")
    if not 0 < margin_rate < 1:
        raise ValueError("margin_rate must be in (0, 1)")

    if discount_rate >= margin_rate:
        return float("inf")
    return float(discount_rate / (margin_rate - discount_rate))


def breakeven_table(discounts, margin_rate: float = GROSS_MARGIN_RATE) -> dict:
    """Break-even lift across a range of discount depths, for reporting."""
    return {float(d): breakeven_lift(float(d), margin_rate) for d in discounts}


@dataclass
class PromoPnL:
    """Profit impact of running a promotion at an observed lift."""

    baseline_units: float
    baseline_profit: float
    promo_units: float
    promo_profit: float
    incremental_profit: float
    incremental_margin_rate: float
    breakeven_lift: float
    observed_lift: float
    profitable: bool

    def __str__(self) -> str:
        verdict = "PROFITABLE" if self.profitable else "LOSS-MAKING"
        return (
            f"Break-even lift required : {self.breakeven_lift:+.1%}\n"
            f"Observed lift            : {self.observed_lift:+.1%}\n"
            f"Baseline gross profit    : {self.baseline_profit:,.0f}\n"
            f"Promoted gross profit    : {self.promo_profit:,.0f}\n"
            f"Incremental profit       : {self.incremental_profit:+,.0f}\n"
            f"Verdict                  : {verdict}"
        )


def promo_pnl(
    baseline_units: float,
    unit_price: float,
    observed_lift: float,
    discount_rate: float,
    margin_rate: float = GROSS_MARGIN_RATE,
) -> PromoPnL:
    """
    Full profit-and-loss for a promotion, given the lift it actually produced.

    Assumes the discount applies to every unit sold during the promotion, which
    is the normal case for a site-wide or category-wide offer. Targeted coupons
    that only reach incremental buyers have better economics and would need a
    different model.
    """
    baseline_profit = baseline_units * unit_price * margin_rate

    promo_units = baseline_units * (1 + observed_lift)
    unit_margin = unit_price * (margin_rate - discount_rate)
    promo_profit = promo_units * unit_margin

    incremental = promo_profit - baseline_profit
    promo_revenue = promo_units * unit_price * (1 - discount_rate)

    return PromoPnL(
        baseline_units=float(baseline_units),
        baseline_profit=float(baseline_profit),
        promo_units=float(promo_units),
        promo_profit=float(promo_profit),
        incremental_profit=float(incremental),
        incremental_margin_rate=float(incremental / promo_revenue) if promo_revenue else 0.0,
        breakeven_lift=breakeven_lift(discount_rate, margin_rate),
        observed_lift=float(observed_lift),
        profitable=bool(incremental > 0),
    )


def decide(
    rel_ci_low: float,
    rel_ci_high: float,
    discount_rate: float,
    margin_rate: float = GROSS_MARGIN_RATE,
) -> dict:
    """
    Turn a confidence interval on lift into a ship / no-ship / inconclusive call.

    This is the step that makes an experiment worth running. The comparison is
    against the break-even lift, not against zero: a promotion can produce a
    real, statistically significant lift and still be the wrong decision, and
    testing against zero cannot see that.

    Three outcomes are possible, and the third is a legitimate result rather
    than a failure:

      SHIP          the whole interval clears break-even
      DO NOT SHIP   the whole interval falls short of break-even
      INCONCLUSIVE  the interval straddles break-even; the test cannot separate
                    a profitable promotion from an unprofitable one, and the
                    honest response is more data, not a coin flip
    """
    threshold = breakeven_lift(discount_rate, margin_rate)

    if np.isinf(threshold):
        return {
            "decision": "DO NOT SHIP",
            "breakeven_lift": threshold,
            "rationale": (
                f"A {discount_rate:.0%} discount at a {margin_rate:.0%} margin sells "
                "at or below cost. No volume response can make it profitable."
            ),
        }

    if rel_ci_low > threshold:
        decision = "SHIP"
        rationale = (
            f"The entire confidence interval ({rel_ci_low:+.1%} to {rel_ci_high:+.1%}) "
            f"exceeds the {threshold:+.1%} break-even lift."
        )
    elif rel_ci_high < threshold:
        decision = "DO NOT SHIP"
        rationale = (
            f"The entire confidence interval ({rel_ci_low:+.1%} to {rel_ci_high:+.1%}) "
            f"falls short of the {threshold:+.1%} break-even lift. The promotion "
            "erodes margin faster than it builds volume."
        )
    else:
        decision = "INCONCLUSIVE"
        rationale = (
            f"The confidence interval ({rel_ci_low:+.1%} to {rel_ci_high:+.1%}) "
            f"straddles the {threshold:+.1%} break-even lift. The experiment cannot "
            "distinguish a profitable promotion from a loss-making one at this "
            "sample size."
        )

    return {"decision": decision, "breakeven_lift": float(threshold), "rationale": rationale}
