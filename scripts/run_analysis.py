#!/usr/bin/env python3
"""
Regenerate every figure and numerical result in the project.

    python scripts/run_analysis.py

Writes PNGs to reports/figures/ and a machine-readable summary to
reports/results.json. The notebooks tell the story; this script is the source
of truth for the numbers, so the README and the notebooks cannot drift apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import audit, data, economics, inference, power, simulation  # noqa: E402
from src.config import ALPHA, POWER, RESULTS_FILE, SEED, ensure_dirs  # noqa: E402
from src.plotting import ACCENT, FILL, INK, MUTED, WARN, save, use_style  # noqa: E402

N_SIMS = 5_000


def main() -> dict:
    ensure_dirs()
    use_style()

    print("Loading data...")
    df = data.build()
    quantity = df["quantity"].to_numpy(dtype=float)
    revenue = df["revenue"].to_numpy(dtype=float)

    baseline_mean = float(quantity.mean())
    baseline_sd = float(quantity.std(ddof=1))
    n_per_arm = len(df) // 2

    results: dict = {
        "meta": {
            "n_rows": int(len(df)),
            "seed": SEED,
            "alpha": ALPHA,
            "power_target": POWER,
            "n_simulations": N_SIMS,
        },
        "baseline": {
            "metric": "quantity",
            "mean": baseline_mean,
            "sd": baseline_sd,
            "n_per_arm": n_per_arm,
        },
    }

    # ---------------------------------------------------------------- audit
    print("Running data audit...")
    audit_results = audit.run_full_audit(df)
    results["audit"] = {
        "uniformity_p": audit_results["uniformity"]["p_value"],
        "categorical": {
            r["feature"]: {"p_value": r["p_value"], "cramers_v": r["cramers_v"]}
            for r in audit_results["categorical"]
        },
        "continuous": {
            r["feature"]: {"pearson_r": r["pearson_r"], "pearson_p": r["pearson_p"]}
            for r in audit_results["continuous"]
        },
        "cv_r2": audit_results["predictability"]["cv_r2_mean"],
        "verdict": audit_results["verdict"],
    }

    # Figure 1: the outcome distribution against what retail data looks like.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    counts = df["quantity"].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=ACCENT, width=0.65)
    axes[0].axhline(len(df) / 4, color=WARN, ls="--", lw=1.2, label="uniform expectation")
    axes[0].set_title("Observed: units per transaction")
    axes[0].set_xlabel("units")
    axes[0].set_ylabel("transactions")
    axes[0].set_xticks(counts.index)
    axes[0].legend()

    rng = np.random.default_rng(SEED)
    realistic = rng.geometric(0.45, 1_000)
    realistic = realistic[realistic <= 4]
    rc = np.bincount(realistic, minlength=5)[1:5]
    axes[1].bar([1, 2, 3, 4], rc, color=MUTED, width=0.65)
    axes[1].set_title("Expected: real basket sizes are skewed")
    axes[1].set_xlabel("units")
    axes[1].set_xticks([1, 2, 3, 4])
    fig.suptitle(
        f"The outcome is flat, not skewed  (uniformity p = {audit_results['uniformity']['p_value']:.2f})",
        y=1.04,
    )
    results["figures"] = {"outcome_distribution": save(fig, "01_outcome_distribution")}

    # Figure 2: independence across every covariate.
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels, pvals = [], []
    for r in audit_results["categorical"]:
        labels.append(r["feature"])
        pvals.append(r["p_value"])
    for r in audit_results["continuous"]:
        labels.append(r["feature"])
        pvals.append(r["pearson_p"])
    labels.append("category x price\n(assortment)")
    pvals.append(audit_results["assortment"]["p_value"])

    bars = ax.barh(labels, pvals, color=ACCENT, height=0.55)
    ax.axvline(0.05, color=WARN, ls="--", lw=1.2, label="alpha = 0.05")
    ax.set_xlim(0, 1)
    ax.set_xlabel("p-value for association with units purchased")
    ax.set_title("No covariate is associated with the outcome")
    ax.legend(loc="lower right")
    for bar, p in zip(bars, pvals):
        ax.text(p + 0.02, bar.get_y() + bar.get_height() / 2, f"{p:.2f}",
                va="center", fontsize=9, color=INK)
    results["figures"]["independence"] = save(fig, "02_independence")

    # ---------------------------------------------------------------- power
    print("Computing power and MDE...")
    mde = power.mde_relative(n_per_arm, baseline_mean, baseline_sd)
    lift_grid = np.linspace(0.005, 0.20, 60)
    _, powers = power.power_curve(lift_grid, n_per_arm, baseline_mean, baseline_sd)
    _, sizes = power.sample_size_curve(lift_grid, baseline_mean, baseline_sd)

    results["power"] = {
        "mde": mde,
        "power_at_lifts": {
            f"{l:.0%}": power.power_for_lift(n_per_arm, l, baseline_mean, baseline_sd)
            for l in (0.02, 0.03, 0.05, 0.10)
        },
        "n_required": {
            f"{l:.0%}": power.n_for_lift(l, baseline_mean, baseline_sd)
            for l in (0.02, 0.03, 0.05, 0.10)
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(lift_grid * 100, powers * 100, color=ACCENT, lw=2)
    axes[0].fill_between(lift_grid * 100, 0, powers * 100, color=FILL, alpha=0.6)
    axes[0].axhline(80, color=WARN, ls="--", lw=1.2, label="80% power")
    axes[0].axvline(mde["relative"] * 100, color=INK, ls=":", lw=1.2,
                    label=f"MDE = {mde['relative']:.1%}")
    axes[0].set_xlabel("true relative lift (%)")
    axes[0].set_ylabel("power (%)")
    axes[0].set_title(f"Power at n = {n_per_arm} per arm")
    axes[0].legend()

    axes[1].plot(lift_grid * 100, sizes, color=ACCENT, lw=2)
    axes[1].axhline(n_per_arm, color=WARN, ls="--", lw=1.2,
                    label=f"available: {n_per_arm}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("target lift to detect (%)")
    axes[1].set_ylabel("required n per arm (log scale)")
    axes[1].set_title("Sample size scales with the inverse square of effect size")
    axes[1].legend()
    results["figures"]["power"] = save(fig, "03_power_and_sample_size")

    # ------------------------------------------------- null calibration
    print(f"Simulating {N_SIMS:,} null experiments...")
    null = simulation.simulate_experiments(quantity, n_sims=N_SIMS, rel_lift=0.0, seed=SEED)
    results["null_calibration"] = {
        "n_sims": null["n_sims"],
        "false_positive_rate": null["reject_rate"],
        "expected": ALPHA,
        "ks_uniform_p": null["ks_uniform_p"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(null["p_values"], bins=20, range=(0, 1), color=ACCENT,
                 edgecolor="white", linewidth=0.6)
    axes[0].axhline(null["n_sims"] / 20, color=WARN, ls="--", lw=1.2,
                    label="uniform expectation")
    axes[0].set_xlabel("p-value")
    axes[0].set_ylabel("simulated experiments")
    axes[0].set_title("Under a true null, p-values are uniform")
    axes[0].legend()

    sig = null["p_values"] < ALPHA
    axes[1].bar(["not significant", "significant"],
                [(~sig).sum(), sig.sum()],
                color=[MUTED, WARN], width=0.5)
    axes[1].axhline(null["n_sims"] * ALPHA, color=INK, ls="--", lw=1.2,
                    label=f"expected at alpha = {ALPHA}")
    axes[1].set_ylabel("simulated experiments")
    axes[1].set_title(
        f"{null['reject_rate']:.1%} of experiments were 'significant'\nwith no effect present"
    )
    axes[1].legend()
    results["figures"]["null_calibration"] = save(fig, "04_null_calibration")

    # -------------------------------------------------- power recovery
    print("Simulating experiments with known effects...")
    recovery = {}
    for lift in (0.02, 0.05, 0.10):
        sim = simulation.simulate_experiments(
            quantity, n_sims=2_000, rel_lift=lift, seed=SEED + int(lift * 1000)
        )
        recovery[f"{lift:.0%}"] = {
            "simulated_power": sim["reject_rate"],
            "analytic_power": power.power_for_lift(n_per_arm, lift, baseline_mean, baseline_sd),
            "mean_recovered_lift": sim["mean_observed_lift"],
        }
    results["power_recovery"] = recovery

    fig, ax = plt.subplots(figsize=(7, 3.8))
    lifts = list(recovery.keys())
    x = np.arange(len(lifts))
    ax.bar(x - 0.18, [recovery[l]["simulated_power"] * 100 for l in lifts],
           width=0.36, color=ACCENT, label="simulated")
    ax.bar(x + 0.18, [recovery[l]["analytic_power"] * 100 for l in lifts],
           width=0.36, color=MUTED, label="analytic formula")
    ax.axhline(80, color=WARN, ls="--", lw=1.2, label="80% target")
    ax.set_xticks(x)
    ax.set_xticklabels([f"true lift {l}" for l in lifts])
    ax.set_ylabel("power (%)")
    ax.set_title("Simulation validates the analytic power calculation")
    ax.legend()
    results["figures"]["power_recovery"] = save(fig, "05_power_recovery")

    # ------------------------------------------------------- peeking
    print("Simulating the effect of peeking...")
    peek = simulation.simulate_peeking(quantity, n_sims=3_000, n_looks=10, seed=SEED)
    results["peeking"] = peek

    look_counts = [1, 2, 5, 10, 20]
    fprs = []
    for k in look_counts:
        r = simulation.simulate_peeking(quantity, n_sims=1_500, n_looks=k, seed=SEED)
        fprs.append(r["fpr_with_peeking"])
    results["peeking_by_looks"] = dict(zip(map(str, look_counts), fprs))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(look_counts, np.array(fprs) * 100, marker="o", color=WARN, lw=2)
    ax.axhline(ALPHA * 100, color=ACCENT, ls="--", lw=1.4,
               label=f"nominal alpha = {ALPHA:.0%}")
    ax.set_xlabel("number of interim looks before stopping")
    ax.set_ylabel("false positive rate (%)")
    ax.set_title("Checking results repeatedly inflates false positives")
    ax.legend()
    results["figures"]["peeking"] = save(fig, "06_peeking")

    # --------------------------------------------------------- CUPED
    print("Demonstrating CUPED variance reduction...")
    rng = np.random.default_rng(SEED)
    cuped_results = {}
    for rho in (0.3, 0.5, 0.7, 0.9):
        # Synthetic pre-period covariate with a known correlation to the
        # outcome. This dataset has no real pre-period, so the demonstration
        # is explicitly constructed; the point is that the mechanism and the
        # theoretical variance reduction agree.
        noise = rng.normal(0, 1, len(quantity))
        x = rho * (quantity - quantity.mean()) / quantity.std() + np.sqrt(1 - rho**2) * noise
        out = simulation.cuped_adjust(quantity, x)
        cuped_results[f"rho={rho}"] = {
            "variance_reduction": out["variance_reduction"],
            "effective_sample_multiplier": 1 / (1 - out["variance_reduction"]),
        }
    results["cuped"] = cuped_results

    # ----------------------------------------------------- economics
    print("Building the decision framework...")
    discounts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    margins = [0.30, 0.40, 0.50]
    breakeven = {
        f"margin={m:.0%}": {f"{d:.0%}": economics.breakeven_lift(d, m) for d in discounts}
        for m in margins
    }
    results["economics"] = {"breakeven_lift": breakeven}

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m, colour in zip(margins, [WARN, ACCENT, INK]):
        vals = [economics.breakeven_lift(d, m) for d in discounts]
        vals = [v if np.isfinite(v) else np.nan for v in vals]
        ax.plot([d * 100 for d in discounts], [v * 100 for v in vals],
                marker="o", lw=2, color=colour, label=f"{m:.0%} gross margin")
    ax.axhspan(0, mde["relative"] * 100, color=FILL, alpha=0.7, zorder=0)
    ax.axhline(mde["relative"] * 100, color=MUTED, ls="--", lw=1.4,
               label=f"detection limit at n={n_per_arm} ({mde['relative']:.1%})")
    ax.set_xlabel("discount depth (%)")
    ax.set_ylabel("volume lift needed to break even (%)")
    ax.set_title(
        "Break-even thresholds sit far above the detection limit,\n"
        "so the decision is answerable even when a small effect is not"
    )
    ax.set_ylim(0, 160)
    ax.legend()
    results["figures"]["breakeven"] = save(fig, "07_breakeven")

    # The decision the framework produces for a representative scenario.
    demo = inference.welch_ttest(quantity[:500], quantity[500:])
    results["worked_decision"] = {
        "observed_lift": demo.rel_lift,
        "ci": [demo.rel_ci_low, demo.rel_ci_high],
        **economics.decide(demo.rel_ci_low, demo.rel_ci_high, discount_rate=0.10),
    }

    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {RESULTS_FILE}")
    print(f"Figures in {RESULTS_FILE.parent / 'figures'}")
    return results


if __name__ == "__main__":
    r = main()
    print("\n" + "=" * 62)
    print("HEADLINE NUMBERS")
    print("=" * 62)
    print(f"Outcome uniformity p-value      : {r['audit']['uniformity_p']:.3f}")
    print(f"Cross-validated R^2 (all feats) : {r['audit']['cv_r2']:+.3f}")
    print(f"MDE at n={r['baseline']['n_per_arm']} per arm         : {r['power']['mde']['relative']:.1%}")
    print(f"Power to detect a 3% lift       : {r['power']['power_at_lifts']['3%']:.1%}")
    print(f"False positive rate (simulated) : {r['null_calibration']['false_positive_rate']:.1%}")
    print(f"FPR after 10 peeks              : {r['peeking']['fpr_with_peeking']:.1%}")
    print(f"Break-even lift, 10% off at 40% : {r['economics']['breakeven_lift']['margin=40%']['10%']:.1%}")
    print("=" * 62)
