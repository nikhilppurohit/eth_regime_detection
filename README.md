# Regime Detection for Crypto: HMM Volatility + Higher-Order Markov Direction

A walk-forward trading study on **ETH/USDT (4-hour bars, 2020-12 → 2025-12)** that
stacks two regime models and tests whether regime information is tradeable out-of-sample.

> **Research question.** Can a volatility regime (Hidden Markov Model) combined with a
> directional regime (higher-order Markov chain) produce out-of-sample trading signals
> that beat buy-and-hold on a risk-adjusted basis — under strictly causal, cost-aware,
> walk-forward evaluation?

## Method in one paragraph

A from-scratch **3-state Gaussian HMM** (EM / Baum-Welch) is fit on Garman-Klass
volatility to label each bar Low / Medium / High vol. Independently, a **3rd-order
Markov chain with backoff smoothing** is fit on discrete Bull/Bear/Noise labels derived
from ADX + Choppiness with hysteresis, yielding P(bull) / P(bear) for the next bar. Both
models are **re-fit every fold** in a walk-forward loop (2000-bar train, 168-bar test).
Signals trade only in Low/Med vol, long if P(bull) > 0.65 and short if P(bear) > 0.60,
sized by conviction × a volatility multiplier, with an ATR / support-resistance trailing
stop. Every signal is formed at `close[t]` and executed at `open[t+1]`; transaction costs
of 0.008% per side are charged. The full derivation is in
[`regime_switching_math.md`](regime_switching_math.md).

## Results (out-of-sample, 52 walk-forward folds)

| Metric | Strategy | Buy & Hold ETH |
|---|---:|---:|
| Total return | **+55.5%** | −25.6% |
| CAGR | **+9.2%** | −7.1% |
| Sharpe (ann.) | **0.90** | 0.23 |
| Sortino (ann.) | 0.88 | 0.30 |
| Max drawdown | **−9.8%** | −79.4% |
| Trades | 480 | 1 |
| Profit factor | 1.43 | — |

![Equity curve](results/equity_regime.png)

## Honest evaluation (the part most backtests skip)

A headline return means little without asking *where the edge comes from* and *whether it
survives scrutiny*. `run_evaluation.py` runs three checks; all numbers below are
out-of-sample and reproducible (`results/phase2/`).

**1. The directional model has no real forecasting skill — and the 0.92 "accuracy" was an
illusion.** Scored with proper probabilistic metrics against baselines:

| Predictor | Log-loss ↓ | Brier ↓ | Accuracy | Balanced acc. |
|---|---:|---:|---:|---:|
| Uniform (1/3 each) | 1.099 | 0.667 | 0.42 | 0.33 |
| Marginal (base rates) | 0.874 | 0.553 | 0.50 | 0.32 |
| **Order-1 Markov** | **0.290** | **0.142** | 0.924 | 0.925 |
| **Order-3 Markov (deployed)** | 0.293 | 0.144 | 0.923 | 0.924 |
| Persistence "next = current" | *n/a* | 0.153 | 0.924 | 0.925 |

The deployed 3rd-order chain does **not** beat a 1st-order chain (log-loss skill vs
order-1: **−1.1%**). Conditioning on the *current* regime captures essentially all the
predictability; the extra history is unjustified. And the celebrated `accuracy ≈ 0.92` is
matched *exactly* by the trivial "next = current" rule — because the hysteresis labels are
extremely sticky, raw accuracy measures autocorrelation, not skill.

![Skill comparison](results/phase2/skill_comparison.png)

**2. In trading terms, the Markov model is not the source of the edge.** Every strategy
below runs through the *same* walk-forward, costs and executor:

| Strategy | Return | Sharpe | Max DD | Trades |
|---|---:|---:|---:|---:|
| Full model (HMM vol + Markov dir.) | +55.5% | 0.90 | −9.8% | 480 |
| **Persistence-momentum** (trade current regime) | **+68.9%** | **0.93** | −11.8% | 481 |
| MA crossover (10/50) | +38.3% | 0.51 | −22.7% | 342 |
| Buy & Hold ETH | −25.6% | 0.23 | −79.4% | 1 |

A trivial "trade the current regime" rule matches or beats the full model. But the strategy
*does* clearly beat generic alternatives and randomness: its return sits at the **99th
percentile** of 400 trade-frequency-matched random-timing nulls (random mean −16.6%). The
genuine value-add is therefore the **volatility-regime risk management** — skipping the
high-vol state, vol-scaled sizing, and the ATR / support-resistance trailing stop (note the
−9.8% max drawdown vs −79% buy-and-hold) — *not* the directional forecast.

![Baselines](results/phase2/baseline_equity.png)

**3. The Sharpe is positive but uncertain.** A stationary block bootstrap (2000 resamples,
preserving autocorrelation) gives Sharpe **0.90, 95% CI [0.08, 1.72]**, with
P(Sharpe > 0) = 0.98. The edge is directionally real on this sample but wide — a single
asset over a single regime cannot pin it down.

![Sharpe bootstrap](results/phase2/sharpe_bootstrap.png)

> **Takeaway.** The interesting finding is a *negative* one, reported transparently: a
> higher-order Markov direction model adds nothing over first-order persistence, and the
> tradeable edge lives in disciplined volatility-regime risk control, not in predicting
> direction. Multiple-testing correction (Deflated Sharpe), nested walk-forward for the
> tuned thresholds, and multi-asset robustness (BTC/SOL) are the next phase.

## Repository layout

```
config.py            # all hyperparameters (single source of truth)
run_strategy.py      # end-to-end strategy driver   -> results/
run_evaluation.py    # honest-evaluation driver      -> results/phase2/
src/
  data.py            # load OHLCV
  features.py        # Garman-Klass vol, ATR, ADX, Choppiness, hysteresis labels
  hmm.py             # from-scratch Gaussian HMM (EM, forward-backward)
  markov.py          # higher-order Markov chain with backoff
  walkforward.py     # causal walk-forward engine (re-fits both models per fold)
  signals.py         # probabilities + vol rank -> long/short/flat
  backtest.py        # bar-by-bar causal executor (costs, stops, S/R trailing)
  metrics.py         # performance metrics + buy-and-hold benchmark
  skill.py           # proper probabilistic-forecast scoring (log-loss/Brier/…)
  baselines.py       # persistence / marginal / MA / random baselines
  significance.py    # stationary block bootstrap for Sharpe / CAGR CIs
  plots.py           # matplotlib figures
results/             # trades.csv, equity.csv, fold_df.csv, metrics.json, figures
  phase2/            # skill + baseline + bootstrap tables and figures
historical_data/     # ETH/USDT OHLCV (4h committed; finer bars via download_data.py)
regime_switching_math.md   # full mathematical derivation
legacy/              # exploratory notebooks that led to the final design
```

## Reproduce

```bash
pip install -r requirements.txt
python run_strategy.py      # strategy -> results/        (480 trades, $15,547.36, Sharpe 0.899)
python run_evaluation.py    # honest eval -> results/phase2/ (skill, baselines, bootstrap)
```

`run_strategy.py` reproduces the results table exactly; `run_evaluation.py` reproduces the
Honest-evaluation section above.

## Causal / anti-lookahead guarantees

- HMM tests on `feat_shifted[t] = log(vol[t-1])`, never the in-sample raw feature.
- Walk-forward train/test windows never overlap; both models re-fit each fold.
- Signal formed at `close[t]`, executed at `open[t+1]`; entry stop uses `ATR[t-1]`.
- S/R trailing stop and all indicators use only closed past bars.
