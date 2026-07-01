"""Phase 2 — honest evaluation of the ETH regime-detection strategy.

Runs three workstreams on top of the exact Phase 1 pipeline (nothing here changes
the deployed strategy):

  1. Directional skill   — score the Markov forecasts with proper probabilistic
     metrics (log-loss, Brier, balanced accuracy) against uniform / marginal /
     order-1 / hard-persistence baselines. Exposes the 0.92-accuracy illusion.
  2. Trading baselines    — run persistence-momentum, MA-crossover and a random null
     through the SAME backtester, so alpha is measured against real alternatives.
  3. Significance         — stationary-bootstrap confidence interval for the Sharpe.

Writes tables + figures to results/phase2/. Run:  python run_evaluation.py
"""

import json
import os

import numpy as np
import pandas as pd

from config import CFG
from src.data import load_ohlcv
from src.features import compute_features
from src.walkforward import run_walkforward
from src.signals import build_signals
from src.backtest import run_backtest
from src.metrics import basic_perf, buy_hold_benchmark
from src import skill
from src import baselines as B
from src.significance import oos_returns, bootstrap_performance
from src.plots import (plot_skill_comparison, plot_baseline_equity,
                       plot_sharpe_bootstrap)

OUT = os.path.join('results', 'phase2')
N_RANDOM = 400          # random-null resamples (trade-frequency-matched)
MA_FAST, MA_SLOW = 10, 50
BOOT_N = 2000           # bootstrap resamples for the Sharpe CI
BLOCK_LEN = 10          # mean block length (bars) for the stationary bootstrap


def _series(equity_arr, index):
    return pd.Series(equity_arr, index=index)


def main():
    os.makedirs(OUT, exist_ok=True)

    # ── Pipeline (identical to run_strategy.py) ──────────────────────────────
    df = load_ohlcv(CFG['data_path'])
    open_, high = df['open'].values, df['high'].values
    low, close = df['low'].values, df['close'].values
    feats = compute_features(df, CFG)
    print(f'Loaded {len(df):,} bars | walk-forward...')
    wf = run_walkforward(feats, df.index, CFG, verbose=False)
    oos_mask = wf.oos_vol_rank >= 0

    m_side, m_size, m_stop = build_signals(
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear, CFG, verbose=False)
    m_trades, m_eq = run_backtest(
        open_, high, low, close, feats.atr_arr, feats.dir_states,
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
        m_side, m_size, m_stop, CFG, verbose=False)

    # ══ 1. DIRECTIONAL SKILL ═════════════════════════════════════════════════
    y = skill.next_state_target(feats.dir_state_int)
    model_proba = skill.stack_proba(wf.oos_p_bull, wf.oos_p_bear, wf.oos_p_noise)
    # Score every predictor on the SAME bars: a model forecast exists, and both
    # the current and next directional labels are real (not warmup).
    mask = skill.valid_mask(model_proba, y) & (feats.dir_state_int >= 0)

    predictors = {
        'uniform':            B.uniform_proba(len(y)),
        'marginal (order0)':  skill.stack_proba(wf.oos_p0_bull, wf.oos_p0_bear, wf.oos_p0_noise),
        'order1':             skill.stack_proba(wf.oos_p1_bull, wf.oos_p1_bear, wf.oos_p1_noise),
        'order3 (model)':     model_proba,
        'persistence (hard)': B.persistence_proba(feats.dir_state_int),
    }
    skill_rows = {name: skill.score_all(p, y, mask) for name, p in predictors.items()}
    skill_df = pd.DataFrame(skill_rows).T[
        ['log_loss', 'brier', 'accuracy', 'balanced_accuracy', 'n_scored']]

    ll = skill_df['log_loss']
    skill_summary = {
        'log_loss_skill_vs_uniform':  skill.skill_score(ll['order3 (model)'], ll['uniform']),
        'log_loss_skill_vs_marginal': skill.skill_score(ll['order3 (model)'], ll['marginal (order0)']),
        'log_loss_skill_vs_order1':   skill.skill_score(ll['order3 (model)'], ll['order1']),
        'model_accuracy':             float(skill_df.loc['order3 (model)', 'accuracy']),
        'persistence_accuracy':       float(skill_df.loc['persistence (hard)', 'accuracy']),
        'model_balanced_accuracy':    float(skill_df.loc['order3 (model)', 'balanced_accuracy']),
    }
    skill_df.to_csv(os.path.join(OUT, 'directional_skill.csv'))
    plot_skill_comparison(skill_df, os.path.join(OUT, 'skill_comparison.png'))

    # ══ 2. TRADING BASELINES ═════════════════════════════════════════════════
    def _bt(side, size, stop):
        return run_backtest(open_, high, low, close, feats.atr_arr, feats.dir_states,
                            wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
                            side, size, stop, CFG, verbose=False)

    pm_trades, pm_eq = _bt(*B.persistence_momentum_signals(
        feats.dir_state_int, wf.oos_vol_rank, CFG))
    ma_trades, ma_eq = _bt(*B.ma_crossover_signals(
        close, wf.oos_vol_rank, CFG, MA_FAST, MA_SLOW))
    bnh, bnh_eq = buy_hold_benchmark(close, oos_mask, df.index, CFG)

    perf = {
        'Strategy (HMM+Markov)': basic_perf(m_eq, m_trades, df.index, CFG),
        'Persistence-momentum':  basic_perf(pm_eq, pm_trades, df.index, CFG),
        f'MA crossover ({MA_FAST}/{MA_SLOW})': basic_perf(ma_eq, ma_trades, df.index, CFG),
        'Buy & Hold ETH': {
            'total_return_pct': bnh['bnh_total_return_pct'], 'cagr_pct': bnh['bnh_cagr_pct'],
            'sharpe': bnh['bnh_sharpe'], 'sortino': bnh['bnh_sortino'],
            'max_drawdown_pct': bnh['bnh_max_drawdown_pct'], 'final_equity': None,
            'total_trades': 1},
    }

    # Random null: trade-frequency-matched coin flips over the same universe.
    print(f'Random null: {N_RANDOM} resamples...')
    rand_ret, rand_sharpe = np.empty(N_RANDOM), np.empty(N_RANDOM)
    rand_eq_mat = np.full((N_RANDOM, len(close)), np.nan)
    for i in range(N_RANDOM):
        rng = np.random.default_rng(1000 + i)
        r_side, r_size, r_stop = B.random_signals(m_side, wf.oos_vol_rank, CFG, rng)
        r_trades, r_eq = _bt(r_side, r_size, r_stop)
        p = basic_perf(r_eq, r_trades, df.index, CFG)
        rand_ret[i] = p['total_return_pct']
        rand_sharpe[i] = p['sharpe']
        rand_eq_mat[i] = r_eq

    model_ret = perf['Strategy (HMM+Markov)']['total_return_pct']
    model_shp = perf['Strategy (HMM+Markov)']['sharpe']
    random_summary = {
        'n_resamples': N_RANDOM,
        'random_return_mean_pct': round(float(np.mean(rand_ret)), 2),
        'random_return_p05_pct':  round(float(np.percentile(rand_ret, 5)), 2),
        'random_return_p95_pct':  round(float(np.percentile(rand_ret, 95)), 2),
        'model_return_pct': model_ret,
        'model_return_percentile': round(float(np.mean(rand_ret < model_ret) * 100), 1),
        'random_sharpe_mean': round(float(np.mean(rand_sharpe)), 3),
        'model_sharpe_percentile': round(float(np.mean(rand_sharpe < model_shp) * 100), 1),
    }

    baselines_df = pd.DataFrame(perf).T[
        ['total_return_pct', 'cagr_pct', 'sharpe', 'sortino', 'max_drawdown_pct', 'total_trades']]
    baselines_df.to_csv(os.path.join(OUT, 'trading_baselines.csv'))

    # Random-null equity band (per-bar percentiles across resamples).
    band_lo = _series(np.nanpercentile(rand_eq_mat, 5, axis=0), df.index)
    band_hi = _series(np.nanpercentile(rand_eq_mat, 95, axis=0), df.index)
    band_med = _series(np.nanpercentile(rand_eq_mat, 50, axis=0), df.index)
    plot_baseline_equity(
        df,
        {'Strategy (HMM+Markov)': _series(m_eq, df.index),
         'Persistence-momentum': _series(pm_eq, df.index),
         'MA crossover': _series(ma_eq, df.index),
         'Buy & Hold ETH': bnh_eq},
        (band_med, band_lo, band_hi), CFG,
        os.path.join(OUT, 'baseline_equity.png'))

    # ══ 3. BOOTSTRAP SIGNIFICANCE ════════════════════════════════════════════
    print(f'Bootstrap: {BOOT_N} stationary resamples...')
    rets = oos_returns(m_eq, df.index)
    boot = bootstrap_performance(rets, CFG['bars_per_year'],
                                 block_mean_len=BLOCK_LEN, n_boot=BOOT_N, seed=42)
    sharpe_dist = boot.pop('_sharpe_dist')
    plot_sharpe_bootstrap(sharpe_dist, boot['sharpe']['point'],
                          boot['sharpe']['ci_low'], boot['sharpe']['ci_high'],
                          os.path.join(OUT, 'sharpe_bootstrap.png'))

    # ── Persist + report ─────────────────────────────────────────────────────
    with open(os.path.join(OUT, 'bootstrap_ci.json'), 'w') as f:
        json.dump(boot, f, indent=2)
    with open(os.path.join(OUT, 'evaluation_summary.json'), 'w') as f:
        json.dump({'directional_skill': skill_summary,
                   'random_null': random_summary,
                   'bootstrap': boot}, f, indent=2)

    print('\n' + '=' * 60)
    print('1. DIRECTIONAL SKILL (lower log-loss / Brier = better)')
    print('=' * 60)
    print(skill_df.to_string())
    print(f"\n  Model log-loss skill vs uniform : {skill_summary['log_loss_skill_vs_uniform']:+.4f}")
    print(f"  Model log-loss skill vs marginal: {skill_summary['log_loss_skill_vs_marginal']:+.4f}")
    print(f"  Model log-loss skill vs order-1 : {skill_summary['log_loss_skill_vs_order1']:+.4f}  <- the honest test")
    print(f"  Raw accuracy  model {skill_summary['model_accuracy']:.3f} vs "
          f"persistence {skill_summary['persistence_accuracy']:.3f}  "
          f"(balanced acc {skill_summary['model_balanced_accuracy']:.3f})")

    print('\n' + '=' * 60)
    print('2. TRADING BASELINES (same folds / costs / execution)')
    print('=' * 60)
    print(baselines_df.to_string())
    print(f"\n  Model return {model_ret:+.2f}% ranks at the "
          f"{random_summary['model_return_percentile']:.0f}th pct of {N_RANDOM} random nulls "
          f"(mean {random_summary['random_return_mean_pct']:+.2f}%).")

    print('\n' + '=' * 60)
    print('3. BOOTSTRAP SHARPE (stationary block bootstrap)')
    print('=' * 60)
    s = boot['sharpe']
    print(f"  Sharpe {s['point']:.3f}  95% CI [{s['ci_low']:.3f}, {s['ci_high']:.3f}]  "
          f"P(Sharpe>0) = {s['p_gt_0']:.3f}")
    print(f'\nArtifacts written to {OUT}/')


if __name__ == '__main__':
    main()
