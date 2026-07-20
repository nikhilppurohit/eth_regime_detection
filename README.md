# Predictable Volatility, Unpredictable Direction — a regime analysis of ETH/USDT

A causal, walk-forward **data-analysis study** of ETH/USDT (4-hour bars, **2017-08-17 →
2025-12-12**, ~18.2k bars) that fits two from-scratch regime models and asks a blunt
question: *which crypto regimes are actually predictable out-of-sample, and which only look
that way because of autocorrelation?*

> **Central finding.** **Volatility is predictable and actionable; direction is not.** A
> hidden Markov model separates future realized volatility into cleanly ordered, highly
> persistent regimes — useful for risk management. A higher-order Markov chain on directional
> labels has **no skill** over a first-order one, and its headline "0.92 accuracy" is a
> persistence illusion. A rule-based strategy that stacks the two *appears* to beat the market
> on the 2020–2025 window, but on the full 2017–2025 history **buy-and-hold wins** — the
> apparent edge was sample-period selection, and all that survives is drawdown control. The
> project is a template for telling genuine predictability apart from measurement artifacts.

## Results at a glance

| Question | Answer (out-of-sample, 2017–2025) |
|---|---|
| Is **volatility** predictable? | **Yes** — regimes are 98.6% sticky and separate forward vol cleanly (High/Low ratio 1.63) |
| Is **direction** predictable? | **No** — order-3 Markov ties order-1 (skill −0.8%); "0.92 accuracy" = a persistence illusion |
| Does the **strategy** beat the market? | **No** — buy-and-hold wins (+1037% vs +76%, Sharpe 0.82 vs 0.75); the only edge is drawdown (−19% vs −81%) |
| Does its Sharpe survive **multiple testing**? | **Yes vs. luck** — Deflated Sharpe 0.975, nested-WF cost −0.007, Reality Check p=0.011 — but that ≠ beating the market |

**For reviewers:** read the four findings below; skim
[`report/report.tex`](report/report.tex) (or the compiled PDF) for the mathematics; run
`python main.py` to reproduce every table and figure end-to-end. The full mathematical
derivation is in [`regime_switching_math.md`](regime_switching_math.md). Licensed MIT.

## How to run

```bash
pip install -r requirements.txt

python main.py              # everything, in order (~25 min) -> results/** + report/figures/
```

`main.py` runs the four stages below; each is also a standalone script (faster if you only
want one). Each re-runs the shared walk-forward internally, so they are independent.

| Command | Writes | Reproduces |
|---|---|---|
| `python run_strategy.py`      | `results/`               | the strategy backtest + equity figure |
| `python run_vol_analysis.py`  | `results/vol_forecast/`  | **Finding 1** — volatility is predictable |
| `python run_evaluation.py`    | `results/phase2/`        | **Finding 2 & 3** — direction isn't; baselines |
| `python run_robustness.py`    | `results/phase3/`        | **Finding 4** — multiple-testing rigor |

Optional: `python download_data.py` re-fetches the ETH history (dependency-free; the CSV is
committed, so this is optional). The report builds from `report/` — see
[`report/README.md`](report/README.md) (upload to Overleaf, or `pdflatex report/report.tex`).

## Method in one paragraph

A from-scratch **3-state Gaussian HMM** (EM / Baum-Welch) is fit on Garman-Klass volatility to
label each bar Low / Med / High vol. Independently, a **3rd-order Markov chain with backoff
smoothing** is fit on discrete Bull/Bear/Noise labels from ADX + Choppiness with hysteresis,
giving P(bull)/P(bear). Both models are **re-fit every fold** in a walk-forward loop (2000-bar
train, 168-bar test; **95 folds, 15,960 out-of-sample bars**). The strategy trades only Low/Med
vol, long if P(bull) > 0.65 / short if P(bear) > 0.60, sized by conviction × a vol multiplier,
with an ATR / support-resistance trailing stop; signals form at `close[t]`, execute at
`open[t+1]`, 0.8 bp/side cost. Full derivation: [`regime_switching_math.md`](regime_switching_math.md)
and [`report/report.tex`](report/report.tex).

## Finding 1 — Volatility *is* predictable, and the regimes are actionable

Realized volatility is strongly autocorrelated, so it is easy to forecast — a naive
random-walk ("persistence") forecast has tiny error. The HMM does **not** try to beat that as a
point forecaster (it quantizes volatility into 3 levels, so its point error is deliberately
larger — reported honestly below). Its job is to turn that predictable volatility into a few
**discrete, persistent, well-separated regimes** you can act on.

**Point-forecast error** (out-of-sample, realized Garman-Klass vol; lower is better):

| Vol forecaster | MAE | RMSE | QLIKE |
|---|---:|---:|---:|
| Persistence (random walk) | **0.000055** | **0.000094** | **0.00007** |
| EWMA (λ=0.94) | 0.000549 | 0.000812 | 0.00453 |
| Rolling mean (30) | 0.000549 | 0.000828 | 0.00479 |
| HMM regime mean | 0.001964 | 0.003001 | 0.06300 |
| Unconditional mean | 0.005400 | 0.006542 | 0.28242 |

The lesson is honest: *volatility is so persistent that a trivial forecast already nails it*
— that itself is the evidence it's predictable. The HMM's value is categorical, not
point-wise:

**Regime separation** — forward realized vol, grouped by the HMM's predicted regime:

| Predicted regime | n | mean fwd vol | median | 90th pct |
|---|---:|---:|---:|---:|
| Low | 5,970 | 0.0116 | 0.0114 | 0.0162 |
| Med | 5,849 | 0.0159 | 0.0161 | 0.0209 |
| High | 4,141 | 0.0190 | 0.0170 | 0.0310 |

Monotone and clean: **High/Low ratio 1.63**, rank correlation with forward vol **0.52**, and
the regimes are **98.6% sticky** (P(regimeₜ = regimeₜ₋₁), vs 0.33 by chance). Knowing today's
regime tells you a lot about tomorrow's risk — which is exactly what the strategy exploits.

![Regime separation](results/vol_forecast/regime_separation.png)
![Volatility forecast skill](results/vol_forecast/vol_forecast_skill.png)

## Finding 2 — Direction is *not* predictable (and 0.92 accuracy is an illusion)

The directional Markov model scored with proper probabilistic metrics against baselines:

| Predictor | Log-loss ↓ | Brier ↓ | Accuracy | Balanced acc. |
|---|---:|---:|---:|---:|
| Uniform (1/3 each) | 1.099 | 0.667 | 0.45 | 0.33 |
| Marginal (base rates) | 0.857 | 0.546 | 0.49 | 0.34 |
| **Order-1 Markov** | **0.292** | **0.144** | 0.923 | 0.921 |
| Order-3 Markov (deployed) | 0.295 | 0.146 | 0.922 | 0.919 |
| Persistence "next = current" | 2.670 † | 0.155 | 0.923 | 0.921 |

† Persistence emits a hard one-hot forecast, so every miss costs `−log(ε)` with the clipping
floor `ε = 1e-15` (`src/skill.py`). Its log-loss is therefore an artifact of `ε`, not a
meaningful comparison — it is reported for completeness but should be read via the Brier score
and the accuracy columns, which are well-defined for hard forecasts.

The deployed 3rd-order chain does **not** beat a 1st-order chain (log-loss skill vs order-1:
**−0.8%**) — the extra history adds nothing. And the celebrated `accuracy ≈ 0.92` is matched
*exactly* by the trivial "next = current" rule, on both raw **and** balanced accuracy — because
the hysteresis labels are extremely sticky. The number measures autocorrelation, not skill.

![Skill comparison](results/phase2/skill_comparison.png)

## Finding 3 — The strategy, and how the numbers lie

Here is the cautionary case study. On the original 5-year window (2020–2025) the strategy
looked like a clear winner (+55% vs buy-and-hold −26%). Extend the test to the **full 8-year
history** and the picture inverts:

| Strategy | Return | CAGR | Sharpe | Max DD | Trades |
|---|---:|---:|---:|---:|---:|
| Full model (HMM vol + Markov dir.) | +76.3% | 7.1% | 0.75 | **−19.5%** | 959 |
| Persistence-momentum (trade current regime) | +96.8% | 8.5% | 0.80 | −21.8% | 959 |
| MA crossover (10/50) | +33.2% | 3.5% | 0.30 | −47.0% | 656 |
| **Buy & Hold ETH** | **+1037.3%** | **39.3%** | **0.82** | −81.1% | 1 |

Three ways the numbers lie, all reported transparently:

1. **Sample-period selection.** Buy-and-hold now beats the strategy on **return and Sharpe** —
   the earlier "outperformance" was an artifact of a window that happened to start near a top
   with a negative buy-and-hold. The *only* robust advantage the strategy retains is drawdown
   (−19% vs −81%).
2. **The direction model isn't the edge.** A trivial "trade the current regime"
   (persistence-momentum) matches or beats the full model. What the strategy *does* beat is
   randomness — its return sits at the **99.8th percentile** of 400 trade-frequency-matched
   random-timing nulls (random mean −19%; its Sharpe is at the 100th) — so it isn't noise; it
   just isn't *direction*.
3. **The genuine value-add is volatility-regime risk management** (Finding 1): skipping
   High-vol, vol-scaled sizing, and the trailing stop — which is what cuts the drawdown to a
   quarter of buy-and-hold's.

![Baselines](results/phase2/baseline_equity.png)

Its Sharpe is positive but wide: stationary block bootstrap gives **0.75, 95% CI [0.11, 1.36]**,
P(Sharpe > 0) = 0.99.

![Sharpe bootstrap](results/phase2/sharpe_bootstrap.png)

## Finding 4 — Does the strategy's Sharpe survive multiple testing?

The thresholds (`long > 0.65`, `short > 0.60`) were tuned after seeing results, so the Sharpe
is optimised over a search. These tests price that in (models frozen; only thresholds/costs
vary). They ask *"is the Sharpe distinguishable from zero/luck given the search?"* — **not**
"does it beat buy-and-hold" (Finding 3 already showed it doesn't).

- **Plateau, not knife-edge.** Over the 13×13 (long, short) grid, Sharpe stays in **[0.68,
  0.78]** (median 0.75) — flat, so little was overfit.
- **Deflated Sharpe.** Correcting for 169 trials, their dispersion, and non-normality (skew
  +0.6, kurtosis 37): PSR (vs 0) = **0.985**, **DSR = 0.975**.
- **Nested walk-forward.** Re-selecting thresholds only on past data and testing on unseen
  bars costs just **−0.007 Sharpe** (deployed 0.887 → nested 0.880 → oracle 0.929, over 12,145
  held-out bars).
- **Data-snooping tests.** White's Reality Check **p = 0.011**, Hansen's SPA **p = 0.009** —
  the best-of-169 beats the do-nothing null after accounting for the search. Cost breakeven is
  **≈23.8 bps/side** (~30× the assumed 0.8 bp).

![Threshold heatmap](results/phase3/threshold_heatmap.png)
![Deflated Sharpe](results/phase3/deflated_sharpe.png)
![Nested walk-forward](results/phase3/nested_equity.png)

> **Takeaway.** The strategy is internally sound (not overfit, Sharpe distinguishable from
> luck) — but on the full sample it does **not** beat buy-and-hold, and its directional model
> has no skill. The real, robust signal in this project is that **volatility regimes are
> predictable and useful for risk control, while directional regimes are not** — and that
> standard performance metrics, over a convenient window, can make an illusory edge look real.

## Repository layout

```
config.py            # all hyperparameters (single source of truth)
main.py              # run everything: strategy -> vol -> evaluation -> robustness
run_strategy.py      # strategy backtest              -> results/
run_vol_analysis.py  # volatility predictability       -> results/vol_forecast/
run_evaluation.py    # directional skill + baselines   -> results/phase2/
run_robustness.py    # selection-bias / multiple test  -> results/phase3/
download_data.py     # dependency-free Binance OHLCV downloader
src/
  data.py            # load OHLCV
  features.py        # Garman-Klass vol, ATR, ADX, Choppiness, hysteresis labels
  hmm.py             # from-scratch Gaussian HMM (EM, forward-backward)
  markov.py          # higher-order Markov chain with backoff
  walkforward.py     # causal walk-forward engine (re-fits both models per fold)
  signals.py         # probabilities + vol rank -> long/short/flat
  backtest.py        # bar-by-bar causal executor (costs, stops, S/R trailing)
  metrics.py         # performance metrics + buy-and-hold benchmark
  skill.py           # probabilistic-forecast scoring (log-loss/Brier/…)
  vol_forecast.py    # volatility baselines, QLIKE, regime separation
  baselines.py       # persistence / marginal / MA / random baselines
  significance.py    # stationary block bootstrap for Sharpe / CAGR CIs
  sensitivity.py     # threshold grid + cost sweep (reuses the single walk-forward)
  deflated_sharpe.py # Probabilistic & Deflated Sharpe Ratio (multiple-testing)
  nested_wf.py       # nested walk-forward: re-select thresholds out-of-sample
  reality_check.py   # White's Reality Check + Hansen's SPA (data-snooping tests)
  plots.py           # matplotlib figures
results/             # strategy + vol_forecast/ + phase2/ + phase3/ tables & figures
report/              # concise LaTeX research note (Overleaf-ready) + figures/
historical_data/     # ETH/USDT OHLCV (4h committed; refetch via download_data.py)
regime_switching_math.md   # full mathematical derivation
```

## Causal / anti-lookahead guarantees

- HMM tests on `feat_shifted[t] = log(vol[t-1])`, never the in-sample raw feature.
- Walk-forward train/test windows never overlap; both models re-fit each fold.
- Signal formed at `close[t]`, executed at `open[t+1]`; entry stop uses `ATR[t-1]`.
- S/R trailing stop and all indicators use only closed past bars.
- Every volatility baseline forecasts bar `t` from information up to `t-1` only.
