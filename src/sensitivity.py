"""Parameter- and cost-sensitivity sweeps for the deployed strategy.

The expensive walk-forward (per-fold HMM + Markov refit) produces `oos_vol_rank` and
`oos_p_bull/bear`, none of which depend on the *signal thresholds*. So a full sweep over
(long_threshold, short_threshold) only re-runs the cheap `build_signals` + `run_backtest`
with a modified cfg — the walk-forward is computed once by the caller and reused here.

`run_grid` returns, besides the summary table, the per-config out-of-sample return matrix
(T bars × K configs). That matrix is the shared **trial set** consumed by the Deflated
Sharpe (dispersion of trial Sharpes), the nested walk-forward (per-config validation
Sharpe), and the Reality-Check / SPA data-snooping tests.
"""

import numpy as np
import pandas as pd

from .signals import build_signals
from .backtest import run_backtest
from .metrics import basic_perf
from .significance import oos_returns


def make_grid(lo, hi, step):
    """Inclusive rounded grid [lo, hi] with spacing `step` (avoids float dust)."""
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 4) for i in range(n)]


def _oos_bar_positions(equity_arr, df_index):
    """Full-array bar indices matching the rows of `oos_returns` (dropna then diff)."""
    eq = pd.Series(equity_arr, index=df_index)
    pos = np.where(~np.isnan(eq.to_numpy()))[0]
    return pos[1:]   # oos_returns drops the first observation via pct_change


def run_grid(open_, high, low, close, feats, wf, df_index, cfg,
             long_grid, short_grid, verbose=True):
    """Sweep (long_threshold, short_threshold). Frozen models; only thresholds vary.

    Returns
    -------
    summary_df : DataFrame, one row per (long, short) config with perf metrics.
    ret_matrix : (T, K) float array of per-bar OOS returns, columns aligned to `configs`.
    configs    : list of (long, short) tuples in column order.
    oos_bars   : (T,) full-array bar indices matching the rows of `ret_matrix`.
    """
    configs = [(lt, st) for lt in long_grid for st in short_grid]
    rows, ret_cols, oos_bars = [], [], None

    for i, (lt, st) in enumerate(configs):
        cfg_c = {**cfg, 'long_threshold': lt, 'short_threshold': st}
        side, size, stop = build_signals(
            wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear, cfg_c, verbose=False)
        trades, eq = run_backtest(
            open_, high, low, close, feats.atr_arr, feats.dir_states,
            wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
            side, size, stop, cfg_c, verbose=False)
        perf = basic_perf(eq, trades, df_index, cfg_c)
        rows.append({'long_threshold': lt, 'short_threshold': st, **perf})
        ret_cols.append(oos_returns(eq, df_index))
        if oos_bars is None:
            oos_bars = _oos_bar_positions(eq, df_index)
        if verbose and (i + 1) % 25 == 0:
            print(f'  grid {i+1}/{len(configs)}...', end='\r')

    summary_df = pd.DataFrame(rows)
    ret_matrix = np.column_stack(ret_cols)   # (T, K)
    if verbose:
        print(f'  grid done: {len(configs)} configs, ret_matrix {ret_matrix.shape}   ')
    return summary_df, ret_matrix, configs, oos_bars


def run_cost_sweep(open_, high, low, close, feats, wf, df_index, cfg,
                   cost_grid, verbose=True):
    """Sweep per-side transaction cost at the deployed thresholds.

    Returns (cost_df, breakeven_cost). `breakeven_cost` is the linearly-interpolated
    per-side cost at which total return first crosses zero (NaN if it never does).
    """
    side, size, stop = build_signals(
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear, cfg, verbose=False)
    rows = []
    for c in cost_grid:
        cfg_c = {**cfg, 'total_cost': c}
        trades, eq = run_backtest(
            open_, high, low, close, feats.atr_arr, feats.dir_states,
            wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
            side, size, stop, cfg_c, verbose=False)
        perf = basic_perf(eq, trades, df_index, cfg_c)
        rows.append({'cost_per_side': c, **perf})
    cost_df = pd.DataFrame(rows)

    # Breakeven: first sign change of total_return_pct across the (ascending-cost) grid.
    ret = cost_df['total_return_pct'].to_numpy(dtype=float)
    cst = cost_df['cost_per_side'].to_numpy(dtype=float)
    breakeven = float('nan')
    for j in range(len(ret) - 1):
        if ret[j] >= 0 >= ret[j + 1] and ret[j] != ret[j + 1]:
            frac = ret[j] / (ret[j] - ret[j + 1])
            breakeven = float(cst[j] + frac * (cst[j + 1] - cst[j]))
            break
    if verbose:
        be = f'{breakeven:.5f}' if breakeven == breakeven else 'none in range'
        print(f'  cost sweep done: {len(cost_grid)} points, breakeven/side = {be}')
    return cost_df, breakeven
