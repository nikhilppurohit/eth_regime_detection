"""Phase 3 — selection bias & multiple-testing rigor.

The deployed signal thresholds (0.65 / 0.60) were tuned after seeing out-of-sample
results, so the headline Sharpe 0.90 is optimised in-sample over the threshold grid. This
driver charges that search its statistical price, in four compounding workstreams — all on
ETH with the models frozen; only the thresholds / costs vary:

  1. Sensitivity grid + cost sweep — Sharpe/return over (long, short) thresholds and over
     transaction costs (heatmap, breakeven cost). Produces the shared trial set.
  2. Deflated / Probabilistic Sharpe — deflate the deployed Sharpe for the number of
     trials, the dispersion across trials, and return non-normality.
  3. Nested walk-forward — re-select thresholds on validation, test on unseen bars; the
     deployed-vs-nested gap is the selection-bias cost.
  4. White's Reality Check / Hansen's SPA — is the best config significant given the search?

Writes tables + figures to results/phase3/. Run:  python run_robustness.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import skew as sp_skew, kurtosis as sp_kurtosis

from config import CFG
from src.data import load_ohlcv
from src.features import compute_features
from src.walkforward import run_walkforward
from src.sensitivity import make_grid, run_grid, run_cost_sweep
from src.deflated_sharpe import sharpe_per_bar, deflated_sharpe_ratio
from src.nested_wf import nested_walkforward
from src.reality_check import reality_check_spa
from src.plots import (plot_threshold_heatmap, plot_cost_sweep,
                       plot_deflated_sharpe, plot_nested_equity)

OUT = os.path.join('results', 'phase3')

# Threshold grid (frozen models; only signal thresholds vary).
GRID_LO, GRID_HI, GRID_STEP = 0.50, 0.80, 0.025      # 13 x 13 = 169 trials
# Cost sweep: 0 -> 30 bps per side, 1 bp resolution (deployed = 0.8 bp). The wide
# range is needed because turnover is low, so breakeven is far out.
COST_GRID = list(np.round(np.linspace(0.0, 0.0030, 31), 6))
# Data-snooping bootstrap.
BOOT_N, BLOCK_LEN, SEED = 2000, 10, 42
# Nested walk-forward.
VAL_FRAC = 1.0 / 3.0


def _snap(value, grid):
    return min(grid, key=lambda x: abs(x - value))


def main():
    os.makedirs(OUT, exist_ok=True)

    # ── Pipeline (walk-forward once; it is threshold-independent) ─────────────
    df = load_ohlcv(CFG['data_path'])
    open_, high = df['open'].values, df['high'].values
    low, close = df['low'].values, df['close'].values
    feats = compute_features(df, CFG)
    print(f'Loaded {len(df):,} bars | walk-forward (once)...')
    wf = run_walkforward(feats, df.index, CFG, verbose=False)

    long_grid = make_grid(GRID_LO, GRID_HI, GRID_STEP)
    short_grid = make_grid(GRID_LO, GRID_HI, GRID_STEP)
    deployed = (_snap(CFG['long_threshold'], long_grid),
                _snap(CFG['short_threshold'], short_grid))

    # ══ 1. SENSITIVITY GRID + COST SWEEP ═════════════════════════════════════
    print(f'Grid: {len(long_grid)}x{len(short_grid)} threshold configs...')
    summary_df, ret_matrix, configs, oos_bars = run_grid(
        open_, high, low, close, feats, wf, df.index, CFG, long_grid, short_grid)
    summary_df.to_csv(os.path.join(OUT, 'sensitivity_grid.csv'), index=False)
    plot_threshold_heatmap(summary_df, os.path.join(OUT, 'threshold_heatmap.png'),
                           metric='sharpe', deployed=deployed)

    print('Cost sweep...')
    cost_df, breakeven = run_cost_sweep(
        open_, high, low, close, feats, wf, df.index, CFG, COST_GRID)
    cost_df.to_csv(os.path.join(OUT, 'cost_sweep.csv'), index=False)
    plot_cost_sweep(cost_df, breakeven, CFG['fee_per_side'] + CFG['slippage_per_side'],
                    os.path.join(OUT, 'cost_sweep.png'))

    # ══ 2. DEFLATED / PROBABILISTIC SHARPE ═══════════════════════════════════
    dep_col = configs.index(deployed)
    dep_ret = ret_matrix[:, dep_col]
    n = len(dep_ret)
    sr_hat = sharpe_per_bar(dep_ret)                       # per-bar
    sk = float(sp_skew(dep_ret)); ku = float(sp_kurtosis(dep_ret, fisher=False))
    # Per-bar Sharpe of every grid trial (dispersion drives the deflation).
    mu = ret_matrix.mean(axis=0); sd = ret_matrix.std(axis=0, ddof=1)
    sr_trials = np.where(sd > 0, mu / sd, 0.0)
    dsr = deflated_sharpe_ratio(sr_hat, sr_trials, n, sk, ku)
    dsr['sharpe_annualized'] = round(sr_hat * np.sqrt(CFG['bars_per_year']), 4)
    with open(os.path.join(OUT, 'deflated_sharpe.json'), 'w') as f:
        json.dump(dsr, f, indent=2)
    plot_deflated_sharpe(sr_trials, sr_hat, dsr['sr0_benchmark'],
                         os.path.join(OUT, 'deflated_sharpe.png'))

    # ══ 3. NESTED WALK-FORWARD ═══════════════════════════════════════════════
    print('Nested walk-forward (re-selecting thresholds)...')
    nested, plot_data = nested_walkforward(
        open_, high, low, close, feats, wf, df.index, CFG,
        configs, ret_matrix, oos_bars, deployed, val_frac=VAL_FRAC)
    with open(os.path.join(OUT, 'nested_wf.json'), 'w') as f:
        json.dump(nested, f, indent=2)
    pd.DataFrame({'date': plot_data['dates'],
                  'deployed_equity': plot_data['deployed_equity'],
                  'nested_equity': plot_data['nested_equity']}).to_csv(
        os.path.join(OUT, 'nested_equity.csv'), index=False)
    plot_nested_equity(plot_data['dates'], plot_data['deployed_equity'],
                       plot_data['nested_equity'], os.path.join(OUT, 'nested_equity.png'))

    # ══ 4. REALITY CHECK / SPA ═══════════════════════════════════════════════
    print(f'Reality Check / SPA: {BOOT_N} block-bootstrap resamples...')
    snoop = reality_check_spa(ret_matrix, block_mean_len=BLOCK_LEN,
                              n_boot=BOOT_N, seed=SEED)
    snoop['best_config'] = list(configs[snoop['best_col']])
    with open(os.path.join(OUT, 'reality_check.json'), 'w') as f:
        json.dump(snoop, f, indent=2)

    # ── Headline summary ─────────────────────────────────────────────────────
    summary = {
        'deployed_config': list(deployed),
        'raw_sharpe_annualized': dsr['sharpe_annualized'],
        'deflated_sharpe': {'psr_vs_0': dsr['psr_vs_0'], 'dsr': dsr['dsr'],
                            'sr0_benchmark': dsr['sr0_benchmark'], 'n_trials': dsr['n_trials']},
        'cost': {'breakeven_per_side': (None if breakeven != breakeven else round(breakeven, 6)),
                 'breakeven_bps': (None if breakeven != breakeven else round(breakeven * 1e4, 2)),
                 'deployed_bps': round((CFG['fee_per_side'] + CFG['slippage_per_side']) * 1e4, 2)},
        'nested_walkforward': {'deployed_sharpe': nested['deployed']['sharpe'],
                               'nested_sharpe': nested['nested']['sharpe'],
                               'oracle_sharpe': nested['oracle']['sharpe'],
                               'deployed_return_pct': nested['deployed']['total_return_pct'],
                               'nested_return_pct': nested['nested']['total_return_pct']},
        'data_snooping': {'reality_check_pvalue': snoop['reality_check_pvalue'],
                          'spa_pvalue': snoop['spa_pvalue'],
                          'best_config': snoop['best_config']},
    }
    with open(os.path.join(OUT, 'robustness_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Console report ───────────────────────────────────────────────────────
    print('\n' + '=' * 64)
    print('1. SENSITIVITY  (frozen models; thresholds vary)')
    print('=' * 64)
    s = summary_df['sharpe']
    print(f"  Deployed {deployed}: Sharpe {summary_df.loc[dep_col,'sharpe']:.3f}, "
          f"return {summary_df.loc[dep_col,'total_return_pct']:+.1f}%")
    print(f"  Grid Sharpe range [{s.min():.3f}, {s.max():.3f}], "
          f"median {s.median():.3f}  ({len(configs)} configs)")
    be = 'none within range' if breakeven != breakeven else f'{breakeven*1e4:.1f} bps/side'
    print(f"  Breakeven cost: {be}  (deployed {summary['cost']['deployed_bps']} bps)")

    print('\n' + '=' * 64)
    print('2. DEFLATED SHARPE  (multiple-testing + non-normality)')
    print('=' * 64)
    print(f"  Deployed SR (ann.) {dsr['sharpe_annualized']:.3f} | per-bar {sr_hat:.4f} | "
          f"skew {sk:+.2f} kurt {ku:.2f} | n {n}")
    print(f"  Trials {dsr['n_trials']} | SR0 benchmark {dsr['sr0_benchmark']:.4f} (per-bar)")
    print(f"  PSR (vs 0)  = {dsr['psr_vs_0']:.3f}")
    print(f"  DSR (vs SR0)= {dsr['dsr']:.3f}   <- survives search+non-normality?")

    print('\n' + '=' * 64)
    print('3. NESTED WALK-FORWARD  (honest, tuning-aware OOS)')
    print('=' * 64)
    print(f"  Tested bars {nested['test_bars']} | reselections {nested['n_reselections']}")
    for lbl in ('deployed', 'nested', 'oracle'):
        p = nested[lbl]
        print(f"  {lbl:9s} Sharpe {p['sharpe']:.3f} | return {p['total_return_pct']:+.1f}% | "
              f"maxDD {p['max_drawdown_pct']:.1f}%")
    print(f"  Selection-bias cost (deployed - nested Sharpe): "
          f"{nested['deployed']['sharpe'] - nested['nested']['sharpe']:+.3f}")

    print('\n' + '=' * 64)
    print('4. DATA SNOOPING  (best-of-family significance)')
    print('=' * 64)
    print(f"  Best config {snoop['best_config']} | per-bar Sharpe {snoop['best_sharpe_per_bar']:.3f}")
    print(f"  White's Reality Check p = {snoop['reality_check_pvalue']:.3f}")
    print(f"  Hansen's SPA       p = {snoop['spa_pvalue']:.3f}  "
          f"({snoop['n_kept_spa']}/{snoop['n_strategies']} strategies kept)")
    print(f'\nArtifacts written to {OUT}/')


if __name__ == '__main__':
    main()
