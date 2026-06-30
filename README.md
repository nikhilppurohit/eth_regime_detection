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

> ⚠️ **Caveat (addressed in later phases).** The headline `markov_accuracy ≈ 0.92` is
> *not* a valid skill measure — the hysteresis labels are highly persistent, so a trivial
> "next = current" predictor scores similarly. Honest, persistence-relative skill metrics
> (log-loss, Brier score, balanced accuracy), significance testing (bootstrap CIs,
> Deflated Sharpe), and multi-asset robustness are the focus of the next development phases.

## Repository layout

```
config.py            # all hyperparameters (single source of truth)
run_strategy.py      # end-to-end driver -> results/
src/
  data.py            # load OHLCV
  features.py        # Garman-Klass vol, ATR, ADX, Choppiness, hysteresis labels
  hmm.py             # from-scratch Gaussian HMM (EM, forward-backward)
  markov.py          # higher-order Markov chain with backoff
  walkforward.py     # causal walk-forward engine (re-fits both models per fold)
  signals.py         # probabilities + vol rank -> long/short/flat
  backtest.py        # bar-by-bar causal executor (costs, stops, S/R trailing)
  metrics.py         # performance metrics + buy-and-hold benchmark
  plots.py           # matplotlib figures
results/             # trades.csv, equity.csv, fold_df.csv, metrics.json, figures
historical_data/     # ETH/USDT OHLCV (4h committed; finer bars via download_data.py)
regime_switching_math.md   # full mathematical derivation
legacy/              # exploratory notebooks that led to the final design
```

## Reproduce

```bash
pip install -r requirements.txt
python run_strategy.py
```

Reproduces the table above exactly (480 trades, final equity $15,547.36, Sharpe 0.899)
and writes all artifacts to `results/`.

## Causal / anti-lookahead guarantees

- HMM tests on `feat_shifted[t] = log(vol[t-1])`, never the in-sample raw feature.
- Walk-forward train/test windows never overlap; both models re-fit each fold.
- Signal formed at `close[t]`, executed at `open[t+1]`; entry stop uses `ATR[t-1]`.
- S/R trailing stop and all indicators use only closed past bars.
