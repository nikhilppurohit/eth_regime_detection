"""Volatility predictability — the positive counterpart to the directional-skill test.

Where `run_evaluation.py` shows the *directional* Markov model has no real skill, this driver
tests the *volatility* side and finds the opposite: the HMM's regimes forecast realized
volatility competitively with (or better than) naive baselines, and — more importantly —
partition future realized volatility into cleanly separated, persistent Low/Med/High buckets
that are directly usable for risk management.

Writes tables + figures to results/vol_forecast/. Run:  python run_vol_analysis.py
"""

import json
import os

import numpy as np

from config import CFG
from src.data import load_ohlcv
from src.features import compute_features
from src.walkforward import run_walkforward
from src import vol_forecast as V
from src.plots import plot_vol_forecast_skill, plot_regime_separation

OUT = os.path.join('results', 'vol_forecast')
EWMA_LAMBDA = 0.94
ROLL_WINDOW = 30      # trailing bars for the rolling-mean baseline


def main():
    os.makedirs(OUT, exist_ok=True)

    df = load_ohlcv(CFG['data_path'])
    feats = compute_features(df, CFG)
    print(f'Loaded {len(df):,} bars | walk-forward...')
    wf = run_walkforward(feats, df.index, CFG, verbose=False)

    realized = feats.vol_vals
    oos_mask = wf.oos_vol_rank >= 0

    # ── 1. Point-forecast skill (all causal: forecast vol[t] from vol ≤ t-1) ──
    forecasts = {
        'HMM regime':  wf.oos_vol_pred,                    # predicted state's mean vol
        'persistence': V.persistence_vol(realized),        # random walk
        f'EWMA (λ={EWMA_LAMBDA})': V.ewma_vol(realized, EWMA_LAMBDA),
        f'rolling ({ROLL_WINDOW})': V.rolling_vol(realized, ROLL_WINDOW),
        'unconditional': V.expanding_vol(realized),
    }
    skill_df = V.score_forecasts(realized, forecasts, extra_mask=oos_mask)
    skill_df.to_csv(os.path.join(OUT, 'vol_forecast_skill.csv'))
    plot_vol_forecast_skill(skill_df, os.path.join(OUT, 'vol_forecast_skill.png'))

    # ── 2. Regime separation + stickiness (the actionable evidence) ──────────
    sep_table, sep_summary = V.regime_separation(wf.oos_vol_rank, realized, horizon=1)
    sep_table.to_csv(os.path.join(OUT, 'regime_separation.csv'))
    plot_regime_separation(sep_table, os.path.join(OUT, 'regime_separation.png'))
    stick = V.stickiness(wf.oos_vol_rank)

    summary = {
        'n_bars': int(len(df)),
        'oos_bars': int(oos_mask.sum()),
        'hmm_qlike': round(float(skill_df.loc['HMM regime', 'qlike']), 6),
        'hmm_qlike_skill_vs_persistence': round(
            float(skill_df.loc['HMM regime', 'qlike_skill_vs_persistence']), 4),
        'best_qlike_model': str(skill_df['qlike'].idxmin()),
        'regime_separation': sep_summary,
        'regime_stickiness': stick,
    }
    with open(os.path.join(OUT, 'vol_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Report ───────────────────────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('1. VOLATILITY FORECAST SKILL (lower MAE / RMSE / QLIKE = better)')
    print('=' * 60)
    print(skill_df.to_string())
    print(f"\n  HMM QLIKE skill vs persistence: "
          f"{summary['hmm_qlike_skill_vs_persistence']:+.4f}  "
          f"(best QLIKE model: {summary['best_qlike_model']})")

    print('\n' + '=' * 60)
    print('2. REGIME SEPARATION  (forward realized vol by predicted regime)')
    print('=' * 60)
    print(sep_table.to_string())
    print(f"\n  High/Low mean-vol ratio: {sep_summary['high_low_ratio']} | "
          f"rank corr (regime, fwd vol): {sep_summary['rank_corr_fwd_vol']} | "
          f"monotone: {sep_summary['monotone']}")
    print(f"  Regime stickiness P(rank_t = rank_t-1): {stick['overall']} "
          f"(random {stick['baseline_random']}) | per-rank {stick['per_rank']}")
    print(f'\nArtifacts written to {OUT}/')


if __name__ == '__main__':
    main()
