"""End-to-end driver for the ETH regime-detection strategy.

Runs the full causal pipeline (features -> walk-forward -> signals -> backtest)
from the modular `src/` package and writes artifacts to `results/`.

Usage:
    python run_strategy.py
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
from src.metrics import compute_metrics, buy_hold_benchmark
from src.plots import plot_equity_and_regime, plot_oos_predictions

RESULTS_DIR = 'results'


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Data
    df = load_ohlcv(CFG['data_path'])
    N = len(df)
    print(f'Loaded {N:,} bars | {df.index[0].date()} to {df.index[-1].date()}')
    open_ = df['open'].values; high = df['high'].values
    low = df['low'].values; close = df['close'].values

    # 2. Features
    feats = compute_features(df, CFG)
    print('Direction distribution:',
          {s: int((feats.dir_states == s).sum()) for s in ['bull', 'bear', 'noise', 'ranging']})

    # 3. Walk-forward (HMM + Markov per fold)
    wf = run_walkforward(feats, df.index, CFG)
    oos_mask = wf.oos_vol_rank >= 0

    # 4. Signals
    print('Signal distribution:')
    signal_side, signal_size, signal_stop_mult = build_signals(
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear, CFG)

    # 5. Backtest
    trades_df, equity_arr = run_backtest(
        open_, high, low, close, feats.atr_arr, feats.dir_states,
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
        signal_side, signal_size, signal_stop_mult, CFG)

    # 6. Metrics + benchmark
    metrics, pnl_regime, pnl_vol, monthly = compute_metrics(
        equity_arr, trades_df, df.index, feats.dir_state_int,
        wf.oos_p_bull, wf.oos_p_bear, wf.oos_p_noise,
        wf.oos_vol_rank, wf.oos_vol_pred, feats.vol_vals, CFG)
    bnh, bnh_eq = buy_hold_benchmark(close, oos_mask, df.index, CFG)
    metrics.update(bnh)
    metrics['n_folds'] = wf.n_folds
    metrics['oos_bars'] = int(oos_mask.sum())

    # 7. Report
    print('\n' + '='*48)
    print('STRATEGY PERFORMANCE')
    print('='*48)
    for k, v in metrics.items():
        print(f'  {k:28s} {v}')
    print('\n── PnL by Entry Regime ──')
    print(pnl_regime.to_string() if len(pnl_regime) > 0 else 'No trades.')
    print('\n── PnL by Vol Rank ──')
    print(pnl_vol.to_string() if len(pnl_vol) > 0 else 'No trades.')
    alpha = metrics['total_return_pct'] - metrics['bnh_total_return_pct']
    print(f"\n── Strategy vs Buy-and-Hold ──")
    print(f"  Strategy: {metrics['total_return_pct']:+.2f}% | "
          f"B&H: {metrics['bnh_total_return_pct']:+.2f}% | Alpha: {alpha:+.2f}%")

    # 8. Persist artifacts
    trades_df.to_csv(os.path.join(RESULTS_DIR, 'trades.csv'), index=False)
    pd.Series(equity_arr, index=df.index, name='equity').to_csv(
        os.path.join(RESULTS_DIR, 'equity.csv'))
    wf.fold_df.to_csv(os.path.join(RESULTS_DIR, 'fold_df.csv'), index=False)
    with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    plot_equity_and_regime(df, equity_arr, trades_df, bnh_eq, feats.dir_states,
                           CFG, os.path.join(RESULTS_DIR, 'equity_regime.png'))
    plot_oos_predictions(df, wf.oos_p_bull, wf.oos_p_bear, wf.oos_vol_rank,
                         wf.oos_markov_order, CFG, os.path.join(RESULTS_DIR, 'oos_predictions.png'))
    print(f'\nArtifacts written to {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
