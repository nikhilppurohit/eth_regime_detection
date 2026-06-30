"""Feature engineering: volatility, ATR, ADX, Choppiness, and the causal
hysteresis state machine that produces directional regime labels.

Ports backtest_3.ipynb cells 3-6 verbatim. All indicators are computed with a
single causal forward pass (no future data). The returned `Features` bundle is
consumed by the walk-forward engine and the backtester.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ── Primitive helpers (cell 3) ───────────────────────────────────────────────
def garman_klass_vol(df, window):
    hl = np.log(df['high'] / df['low'])
    co = np.log(df['close'] / df['open'])
    per_bar = np.sqrt(np.maximum(0.5 * hl**2 - (2 * np.log(2) - 1) * co**2, 0))
    return per_bar.rolling(window).mean()


def wilder_smooth(arr, period):
    out = np.full(len(arr), np.nan)
    s = period - 1
    if s >= len(arr):
        return out
    out[s] = float(np.nanmean(arr[:period]))
    for i in range(s + 1, len(arr)):
        out[i] = out[i-1] * (period-1)/period + arr[i]/period
    return out


@dataclass
class Features:
    """All causal feature arrays, aligned to the price index (length N)."""
    feat_raw: np.ndarray        # log(GK_vol[t])    — training feature
    feat_shifted: np.ndarray    # log(GK_vol[t-1])  — deployment (causal) feature
    vol_vals: np.ndarray        # raw GK vol         — for HMM accuracy metric
    atr_arr: np.ndarray
    adx_arr: np.ndarray
    plus_di_arr: np.ndarray
    minus_di_arr: np.ndarray
    chop_arr: np.ndarray
    composite: np.ndarray
    dir_states: np.ndarray      # object array of 'bull'/'bear'/'noise'/'ranging'
    dir_state_int: np.ndarray   # int8; 0=bull 1=bear 2=noise/ranging, -1=warmup


def compute_features(df, cfg):
    """Compute every feature array from an OHLCV DataFrame. Behavior-identical
    to running cells 3-6 of the original notebook."""
    N = len(df)
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values

    # ── Volatility features (cell 4) ─────────────────────────────────────────
    vol_raw = garman_klass_vol(df, cfg['vol_window'])
    vol_shifted = vol_raw.shift(1)
    vol_vals = vol_raw.values.copy()
    feat_raw = np.log(vol_raw.replace(0, np.nan).values)
    feat_shifted = np.log(vol_shifted.replace(0, np.nan).values)

    # True range (shared by ATR, ADX, Choppiness); length N-1
    hl_atr = high[1:] - low[1:]
    hpc_atr = np.abs(high[1:] - close[:-1])
    lpc_atr = np.abs(low[1:] - close[:-1])
    tr1 = np.maximum(hl_atr, np.maximum(hpc_atr, lpc_atr))

    atr_sm = wilder_smooth(tr1, cfg['atr_period'])
    atr_arr = np.concatenate([[np.nan], atr_sm])

    # ── ADX + Choppiness (cell 5) ────────────────────────────────────────────
    ADX_P = cfg['adx_period']
    CHOP_P = cfg['chop_period']

    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    sm_tr = wilder_smooth(tr1, ADX_P)
    sm_plus_dm = wilder_smooth(plus_dm, ADX_P)
    sm_minus_dm = wilder_smooth(minus_dm, ADX_P)

    safe_tr = np.where(sm_tr == 0, np.nan, sm_tr)
    plus_di = 100 * sm_plus_dm / safe_tr
    minus_di = 100 * sm_minus_dm / safe_tr
    di_sum = plus_di + minus_di
    dx = np.where(di_sum == 0, 0.0, 100 * np.abs(plus_di - minus_di) / di_sum)
    adx_raw = wilder_smooth(dx, ADX_P)

    adx_arr = np.concatenate([[np.nan], adx_raw])
    plus_di_arr = np.concatenate([[np.nan], plus_di])
    minus_di_arr = np.concatenate([[np.nan], minus_di])

    tr1_s = pd.Series(np.concatenate([[np.nan], tr1]))
    hh = pd.Series(high).rolling(CHOP_P).max()
    ll_chop = pd.Series(low).rolling(CHOP_P).min()
    atr_sum = tr1_s.rolling(CHOP_P).sum()
    hl_range = (hh - ll_chop).replace(0, np.nan)
    chop_arr = (100 * np.log10(atr_sum / hl_range) / np.log10(CHOP_P)).values

    adx_norm = np.clip(adx_arr / 50.0, 0, 1)
    chop_norm = np.clip((100 - chop_arr) / 61.8, 0, 1)
    composite = 0.5 * adx_norm + 0.5 * chop_norm

    # ── Hysteresis state machine (cell 5, causal forward pass) ───────────────
    TREND_ON = cfg['trend_on']
    TREND_OFF = cfg['trend_off']
    RANGE_ON = cfg['range_on']
    RANGE_OFF = cfg['range_off']

    dir_states = np.full(N, 'noise', dtype=object)
    state = 'noise'
    for i in range(N):
        c = composite[i]
        if np.isnan(c):
            dir_states[i] = 'noise'
            continue
        if state in ('bull', 'bear'):
            if c < TREND_OFF:
                state = 'noise'
            else:
                state = 'bull' if plus_di_arr[i] > minus_di_arr[i] else 'bear'
        elif state == 'ranging':
            if c > RANGE_OFF:
                state = 'noise'
        else:
            if c > TREND_ON:
                state = 'bull' if plus_di_arr[i] > minus_di_arr[i] else 'bear'
            elif c < RANGE_ON:
                state = 'ranging'
        dir_states[i] = state

    # ── Integer labels with warmup sentinel (cell 6) ─────────────────────────
    DIR_MAP = {'bull': 0, 'bear': 1, 'noise': 2, 'ranging': 2}
    dir_state_int = np.array([DIR_MAP[s] for s in dir_states], dtype=np.int8)
    warmup_mask = np.isnan(adx_arr) | np.isnan(chop_arr)
    dir_state_int[warmup_mask] = -1

    return Features(
        feat_raw=feat_raw, feat_shifted=feat_shifted, vol_vals=vol_vals,
        atr_arr=atr_arr, adx_arr=adx_arr, plus_di_arr=plus_di_arr,
        minus_di_arr=minus_di_arr, chop_arr=chop_arr, composite=composite,
        dir_states=dir_states, dir_state_int=dir_state_int,
    )
