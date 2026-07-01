# Phase 2 notes — honest evaluation

Reproduce with `python run_evaluation.py` (writes `results/phase2/`). All numbers are
out-of-sample over 52 walk-forward folds (8,736 scored bars).

## What was added (all additive; Phase 1 parity preserved)
- `src/walkforward.py` — also emits order-1 and order-0 (marginal) forecasts from the
  *same* per-fold fitted Markov chain, so baseline coverage is identical to the deployed
  order-3 forecast. Existing outputs are unchanged (`run_strategy.py` still prints 480
  trades / $15,547.36 / Sharpe 0.899).
- `src/skill.py` — multiclass log-loss, Brier, accuracy, balanced accuracy, confusion
  matrix, skill score.
- `src/baselines.py` — directional (uniform, hard-persistence) + trading (persistence-
  momentum, MA crossover, random-null) baselines. Trading baselines reuse the strategy's
  vol universe (Low/Med only) and sizing, so gaps reflect *timing*.
- `src/significance.py` — Politis–Romano stationary block bootstrap for Sharpe / CAGR.
- `src/metrics.py::basic_perf` — forecast-free perf summary for baselines.

## Parameter choices
- Random null: **N = 400** resamples, sides drawn to match the model's own
  {long, short, flat} frequency over the tradeable universe (seeds 1000..1399).
- Bootstrap: **2000** resamples, mean block length **10 bars** (~1.7 days at 4h),
  seed 42, 95% percentile CI.
- MA-crossover baseline: fast **10** / slow **50** bars (SMA, causal).

## Key findings (reported transparently)
1. Log-loss: order-3 (0.293) ≈ order-1 (0.290); skill vs order-1 = **−1.1%**. Higher order
   adds nothing. Both beat marginal (0.874) and uniform (1.099).
2. The `accuracy ≈ 0.92` illusion: hard "next = current" scores accuracy 0.924 and even
   balanced accuracy 0.925 — matching the model. Sticky labels ⇒ accuracy ≠ skill.
3. Trading: persistence-momentum (+68.9%, Sharpe 0.93) matches/beats the full model
   (+55.5%, 0.90); MA crossover +38%; B&H −26%. But the model beats random timing at the
   **99th percentile** (random mean −16.6%). Edge = vol-regime risk management, not
   direction (max DD −9.8% vs −79% B&H).
4. Sharpe 0.90, 95% CI **[0.08, 1.72]**, P(>0) = 0.98 — positive but wide.

## Deferred to Phase 3
Deflated / Probabilistic Sharpe (multiple-testing on the v1→v2→v3 threshold tuning),
nested walk-forward, White's Reality Check / SPA, multi-asset BTC/SOL, sensitivity heatmaps.
