"""Nested walk-forward over the signal thresholds — the honest, tuning-aware OOS.

The deployed thresholds (0.65 / 0.60) were chosen after inspecting out-of-sample results,
so the reported Sharpe is optimised in-sample over the threshold grid. This module removes
that bias: it re-selects the thresholds on a *validation* slice and only ever measures the
selected config on the *following, unseen* bars.

Scheme (expanding validation): walk the OOS timeline; for each test block of `step` bars,
choose the config with the best Sharpe on **all earlier** OOS bars, then apply that config's
signals to the block. The blocks are stitched into a single combined signal array and run
through `run_backtest` **once**, so position handling across block boundaries is exact (no
return-splicing approximation). Models, features and the walk-forward geometry are frozen —
only the thresholds are selected — so the deployed-vs-nested gap is purely the selection cost.
"""

import numpy as np
import pandas as pd

from .signals import build_signals
from .backtest import run_backtest
from .significance import oos_returns


def _perf_from_returns(ret, bars_per_year):
    """Annualised Sharpe, total return %, CAGR %, max drawdown % from per-bar returns."""
    ret = np.asarray(ret, dtype=np.float64)
    if len(ret) == 0:
        return {'sharpe': 0.0, 'total_return_pct': 0.0, 'cagr_pct': 0.0, 'max_drawdown_pct': 0.0}
    s = ret.std()
    sharpe = float(ret.mean() / s * np.sqrt(bars_per_year)) if s > 0 else 0.0
    curve = np.cumprod(1.0 + ret)
    total_ret = float(curve[-1] - 1.0) * 100
    years = len(ret) / bars_per_year
    cagr = float((curve[-1] ** (1.0 / max(years, 1e-9)) - 1.0) * 100)
    peak = np.maximum.accumulate(curve)
    max_dd = float(((curve - peak) / peak).min() * 100)
    return {'sharpe': round(sharpe, 4), 'total_return_pct': round(total_ret, 2),
            'cagr_pct': round(cagr, 2), 'max_drawdown_pct': round(max_dd, 2)}


def _sharpe_per_col(ret_slice):
    """Per-column non-annualised Sharpe of a (rows, K) slice (0 where degenerate)."""
    if ret_slice.shape[0] < 2:
        return np.zeros(ret_slice.shape[1])
    mu = ret_slice.mean(axis=0)
    sd = ret_slice.std(axis=0)
    return np.where(sd > 0, mu / sd, 0.0)


def nested_walkforward(open_, high, low, close, feats, wf, df_index, cfg,
                       configs, ret_matrix, oos_bars, deployed_config,
                       val_frac=1.0 / 3.0, step=None):
    """Run the nested-selection walk-forward. Returns (result_dict, plot_data)."""
    N = len(close)
    T, K = ret_matrix.shape
    step = int(step or cfg['step_size'])
    v0 = int(T * val_frac)                       # first tested OOS position
    bpy = cfg['bars_per_year']

    # Pre-build every config's signal arrays once (cheap; thresholds only).
    sig = []
    for (lt, st) in configs:
        cfg_c = {**cfg, 'long_threshold': lt, 'short_threshold': st}
        sig.append(build_signals(wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
                                 cfg_c, verbose=False))

    # Combined signal arrays: flat everywhere, then filled per test block with the
    # config chosen on the expanding validation window.
    comb_side = np.full(N, 'flat', dtype=object)
    comb_size = np.zeros(N, dtype=np.float64)
    comb_stop = np.zeros(N, dtype=np.float64)

    selections = []
    for p in range(v0, T, step):
        end = min(p + step, T)
        c_star = int(np.argmax(_sharpe_per_col(ret_matrix[:p, :])))   # expanding validation
        bars = oos_bars[p:end]
        s_side, s_size, s_stop = sig[c_star]
        comb_side[bars] = s_side[bars]
        comb_size[bars] = s_size[bars]
        comb_stop[bars] = s_stop[bars]
        selections.append({'test_start': str(df_index[oos_bars[p]].date()),
                           'config': configs[c_star]})

    # One exact backtest of the stitched schedule.
    _, nested_eq = run_backtest(
        open_, high, low, close, feats.atr_arr, feats.dir_states,
        wf.oos_vol_rank, wf.oos_p_bull, wf.oos_p_bear,
        comb_side, comb_size, comb_stop, cfg, verbose=False)
    nested_ret_full = oos_returns(nested_eq, df_index)               # length T

    # Compare deployed / nested / in-hindsight-best over the SAME tested region [v0:].
    dep_col = configs.index(deployed_config)
    test = slice(v0, T)
    nested_ret = nested_ret_full[test]
    deployed_ret = ret_matrix[test, dep_col]
    oracle_col = int(np.argmax(_sharpe_per_col(ret_matrix[test, :])))

    result = {
        'scheme': 'expanding-validation, threshold-only selection',
        'n_configs': K,
        'val_frac': round(val_frac, 4),
        'step_bars': step,
        'test_bars': int(T - v0),
        'deployed_config': list(deployed_config),
        'deployed': _perf_from_returns(deployed_ret, bpy),
        'nested': _perf_from_returns(nested_ret, bpy),
        'oracle_config': list(configs[oracle_col]),
        'oracle': _perf_from_returns(ret_matrix[test, oracle_col], bpy),
        'selection_counts': _count_selections(selections),
        'n_reselections': len(selections),
    }

    # Equity curves over the tested region for plotting (start both at init_capital).
    init = cfg['init_capital']
    test_dates = df_index[oos_bars[v0:T]]
    plot_data = {
        'dates': test_dates,
        'deployed_equity': init * np.cumprod(1.0 + deployed_ret),
        'nested_equity': init * np.cumprod(1.0 + nested_ret),
    }
    return result, plot_data


def _count_selections(selections):
    """Frequency of each selected config (as 'long/short' strings), most-used first."""
    from collections import Counter
    c = Counter(f"{cfg_[0]}/{cfg_[1]}" for s in selections for cfg_ in [s['config']])
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))
