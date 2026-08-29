# Retail Promotion Experiment Design & Inference

A simulation-validated toolkit for designing and analysing retail pricing
experiments — power analysis, false-positive calibration, variance reduction,
and a profit-based decision rule.

The project began as a conventional A/B test on a public retail dataset. A data
audit run before any testing showed the dataset could not support that analysis,
so the project became something more useful: a set of tools that answer the
questions a retailer needs answered *before* running a pricing test, each one
validated by simulation against a known ground truth.

```
python scripts/run_analysis.py    # regenerates every figure and number below
pytest                            # 87 tests
```

---

## The audit that redirected the project

The dataset is [Retail Sales and Customer Demographics](https://www.kaggle.com/datasets/mohammadtalib786/retail-sales-dataset)
(1,000 transactions), used in hundreds of public A/B testing notebooks. Before
running any test, I checked whether the outcome was related to anything at all
in the file.

| Test | Result | Interpretation |
|---|---|---|
| Units per transaction, uniformity | χ² p = 0.75 | Flat across 1–4; real baskets are right-skewed |
| Units × product category | p = 0.46, V = 0.04 | Independent |
| Units × gender | p = 0.80, V = 0.03 | Independent |
| Units × price tier | p = 0.23, V = 0.07 | Independent — no price sensitivity |
| Units × age | r = −0.024, p = 0.45 | Independent |
| Category × price tier | p = 0.66, V = 0.03 | **No assortment structure at all** |
| Gradient boosting, all features, 5-fold CV | **R² = −0.07** | Worse than predicting the mean |

![Outcome distribution](reports/figures/01_outcome_distribution.png)
![Independence](reports/figures/02_independence.png)

The outcome is a discrete uniform draw, independent of every covariate. Category
and price are independent of each other, meaning even the product catalogue is
random — beauty products cost the same as electronics.

**The dataset is a table of independent random draws with retail column names.**
No causal or observational analysis of promotional effect is possible on it. Not
difficult — impossible.

This matters beyond one dataset. At α = 0.05, roughly one test in twenty returns
"significant" on pure noise. Run enough tests on a file like this and you will
always find something to write up.

---

## What the project does instead

The dataset can't support a causal claim, but its marginal distributions make a
realistic substrate for simulation — and in simulation the ground truth is known,
so results can be *checked* rather than asserted.

### 1. Power and the minimum detectable effect

The question a null result is meaningless without.

![Power and sample size](reports/figures/03_power_and_sample_size.png)

At 500 per arm, the minimum detectable effect is a **8.0% relative lift**.
Against smaller effects:

| True lift | Power | Would be missed | n needed per arm |
|---|---|---|---|
| 2% | 10.8% | 89% of the time | 7,969 |
| 3% | 18.3% | 82% of the time | 3,542 |
| 5% | 41.8% | 58% of the time | 1,276 |
| 10% | 93.9% | 6% of the time | 320 |

A real 3% promotional lift would have been missed four times in five. Sample
size scales with the *inverse square* of the effect — each halving of the target
lift costs roughly 4× the data.

### 2. False-positive calibration

Does the pipeline lie when nothing is happening? 5,000 simulated experiments with
no effect present:

![Null calibration](reports/figures/04_null_calibration.png)

Rejection rate **5.4%** against a nominal 5%, with p-values uniform on [0,1]
(KS p = 0.30). The pipeline is correctly calibrated — which is the licence to
trust it on real data.

The uniform histogram is the point worth internalising: under a true null, p =
0.03 is exactly as likely as p = 0.83. A single "p = 0.047" is not evidence of
anything.

### 3. Effect recovery

Calibration under the null is only half the requirement. A test that never
rejects is perfectly calibrated and perfectly useless.

![Power recovery](reports/figures/05_power_recovery.png)

Injecting effects of known size and measuring recovery — simulated power matches
the analytic formula across the range, and Welch's t-test, a Poisson GLM,
bootstrap intervals, and Mann–Whitney all recover an injected 10% lift with
intervals covering the truth.

### 4. The cost of peeking

Everything above assumes the experiment is analysed **once**. Nobody does that.

![Peeking](reports/figures/06_peeking.png)

| Interim looks | False positive rate |
|---|---|
| 1 | 5.9% |
| 2 | 9.3% |
| 5 | 14.0% |
| 10 | **19.3%** |
| 20 | 24.6% |

Checking a dashboard ten times and stopping at the first p < 0.05 turns a
nominal 5% error rate into roughly 20%. One in five "wins" is noise. This is the
default behaviour of anyone with dashboard access and a deadline.

### 5. Variance reduction with CUPED

Detecting a 3% lift needs ~3,500 per arm — weeks of traffic on a real platform.
CUPED buys some of it back by removing variance a pre-experiment covariate can
explain.

| Covariate correlation | Variance reduction | n for 3% lift | Saving |
|---|---|---|---|
| 0.3 | 7.5% | 3,275 | 8% |
| 0.5 | 21.4% | 2,784 | 21% |
| 0.7 | 50.1% | 1,767 | **50%** |
| 0.9 | 80.9% | 677 | 81% |

Observed reduction matches the theoretical ρ² throughout. At ρ = 0.7 the
required sample halves.

### 6. The decision rule

The step that makes an experiment worth running. A discount gives away margin on
**every** unit sold, including the ones that would have sold anyway — so a
promotion can lift volume, clear its significance test, and still lose money.

Setting promoted profit equal to baseline profit gives the break-even lift:

$$L^* = \frac{d}{m - d}$$

where *d* is discount depth and *m* the gross margin rate. Price and volume
cancel out, so the threshold is computable **before** the experiment runs.

![Break-even](reports/figures/07_breakeven.png)

| | 5% off | 10% off | 15% off | 20% off | 25% off | 30% off |
|---|---|---|---|---|---|---|
| **30% margin** | 20% | 50% | 100% | 200% | 500% | impossible |
| **40% margin** | 14% | 33% | 60% | 100% | 167% | 300% |
| **50% margin** | 11% | 25% | 43% | 67% | 100% | 150% |

A 10% discount at a 40% margin needs a **33% volume lift** just to hold profit
flat. Testing against zero cannot see this.

The framework returns three verdicts, and the third is a real result rather than
a failure to produce one:

| Scenario | 95% CI on lift | Discount | Break-even | Decision |
|---|---|---|---|---|
| Strong lift, shallow discount | [+45%, +60%] | 10% | +33% | SHIP |
| Real but insufficient lift | [+5%, +15%] | 10% | +33% | DO NOT SHIP |
| Wide interval, deep discount | [+60%, +140%] | 20% | +100% | INCONCLUSIVE |
| Flat result | [−3%, +4%] | 10% | +33% | DO NOT SHIP |

Row two is the one that matters. A +5% to +15% lift is real, positive, and would
read as a clear win on any dashboard. Against a 33% break-even it destroys
margin.

---

## The result that reframes everything

Notebook 03 concludes this sample is badly underpowered — it cannot detect a 3%
lift, and its detection limit is 8%.

But the break-even lift for a 10% discount is **33%**, which sits far *above*
that limit.

So the experiment is entirely adequate for the decision it has to support. It
cannot tell you whether the true lift is 1% or 3%, and it doesn't need to —
**both answers lead to the same call**. All it has to do is rule out 33%, and it
does that comfortably.

Designing an experiment to detect *an effect* and designing one to support *a
decision* are different problems. The second is easier, and it is the one that
was actually asked. Reporting "underpowered, inconclusive" here would answer the
wrong question and throw away a usable result.

---

## Methodological choices

Several differ from what tutorials typically do, and each is defended where it
appears in the code.

**Welch's t-test by default, with no variance pre-test.** The common pattern of
running Levene's test and then choosing between pooled and Welch makes the test
choice data-dependent, which inflates Type I error. Welch costs almost nothing
when variances are equal.

**Normality of the raw outcome is never tested.** It isn't the assumption. The
assumption is approximate normality of the *sampling distribution of the mean*,
which the CLT delivers at these sample sizes. Shapiro–Wilk on a bounded integer
outcome tests the wrong thing and, at large n, rejects for deviations too small
to matter.

**Counts modelled as counts.** A Poisson GLM with a log link estimates
multiplicative lift directly, with a robust (HC1) covariance.

**Confidence intervals everywhere, on relative lift.** A p-value cannot support
a decision. The CI on relative lift is what the break-even comparison consumes.

**ω² alongside η².** Eta squared is biased upward and bounded below by zero, so
it always reports some apparent effect. Omega squared goes negative when nothing
is there, which is the honest answer.

**The randomisation unit is checked, not assumed.** Each customer appears exactly
once here, so transaction-level and customer-level randomisation coincide and
unclustered standard errors are valid. That is a property of this dataset, and
the check fails loudly if it ever stops holding.

**Sample Ratio Mismatch check.** If arm sizes deviate from the intended split by
more than chance, randomisation is broken and no downstream care can repair it.

---

## Repository layout

```
├── data/raw/                        committed, so the pipeline is reproducible
├── src/
│   ├── config.py                    paths resolved relative to repo root
│   ├── data.py                      loading, cleaning, randomisation-unit check
│   ├── audit.py                     independence, uniformity, predictability
│   ├── inference.py                 Welch, effect sizes, bootstrap, Poisson GLM
│   ├── power.py                     MDE, sample size, power curves
│   ├── simulation.py                calibration, peeking, CUPED, SRM
│   ├── economics.py                 break-even lift, promo P&L, decision rule
│   └── plotting.py                  shared figure style
├── notebooks/
│   ├── 01_problem_and_design.ipynb       pre-registered analysis plan
│   ├── 02_data_audit.ipynb               the finding that redirected the project
│   ├── 03_power_and_mde.ipynb            what this sample could detect
│   ├── 04_null_calibration.ipynb         false positives and peeking
│   ├── 05_effect_recovery_and_cuped.ipynb  recovery + variance reduction
│   └── 06_decision_framework.ipynb       break-even and the ship decision
├── tests/                           87 tests
├── scripts/run_analysis.py          regenerates all figures and results.json
└── reports/
    ├── figures/                     7 figures
    └── results.json                 machine-readable numbers
```

## Testing

87 tests, validated against independent implementations (scipy, statsmodels) or
against values derivable by hand — never against a function's own output.

```
pytest              # 87 passed
```

Representative cases:

- Welch statistic, p-value, and Satterthwaite dof match scipy to 1e-10
- CI and p-value never disagree about significance (catches mismatched SE/dof)
- Cohen's d = 1.0 exactly for a hand-constructed case with pooled SD = 1
- Break-even formula verified against a direct numerical profit calculation
- Break-even shown independent of price and volume, as the algebra requires
- Sample size confirmed to scale as the inverse square of effect size
- Poisson GLM recovers an injected 20% lift to within 3 percentage points
- Null simulation rejects at 5% ± 1.2%, with p-values passing a uniformity test
- CUPED variance reduction matches ρ² and leaves the mean unchanged

The audit findings are pinned as tests too, so if the upstream data ever gains
real structure, the suite fails and the project's framing gets revisited.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/run_analysis.py
pytest
```

Every stochastic operation derives from a single seed in `src/config.py`. Paths
resolve relative to the repository root, so the notebooks run identically on any
clone.

## Limitations

- The dataset contains no real promotional effect, so **no claim is made about
  how discounting affects these customers**. Everything here is experiment
  design and inference methodology validated by simulation.
- Break-even calculations assume the discount applies to all units sold.
  Targeted coupons reaching only incremental buyers have better economics and
  need a different model.
- The CUPED demonstration uses a synthetic covariate, since this dataset has one
  row per customer and no pre-period. The mechanism and the theoretical variance
  reduction are verified; the correlations achievable in practice are an
  empirical question.
- The margin rate (40%) is a stated assumption, not a measurement.

## License

MIT
