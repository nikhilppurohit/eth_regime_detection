"""Baselines for the honest Phase 2 evaluation.

Two kinds:

1. Directional probability baselines (same (N, 3) shape as the model forecast),
   used with src/skill.py to answer "does the Markov model beat trivial rules?":
     * uniform      — 1/3 each (information floor; log-loss = ln 3 ≈ 1.099)
     * persistence  — hard one-hot on the *current* state (the classic
                      "next = current" rule that inflates raw accuracy)
   (Order-0 marginal and order-1 baselines are emitted directly by the walk-forward
   from the same fitted chain — see src/walkforward.py.)

2. Trading-signal baselines that flow through the SAME `run_backtest` engine as the
   strategy (identical folds, costs and execution), so PnL is compared apples-to-apples
   against real alternatives rather than only buy-and-hold:
     * persistence-momentum — trade the current hysteresis regime directly
     * MA crossover         — classic fast/slow simple-moving-average rule
     * random               — long/short/flat drawn to match the model's own trade
                              frequency and vol universe (a permutation-style null)

All trading baselines trade the strategy's universe (Low/Med vol only, `vol_rank`
in {0, 1}) and reuse its sizing convention, so any performance gap reflects *timing*,
not a different risk budget.
"""

import numpy as np

from .signals import VOL_SIZE_MULT   # {0: 1.5, 1: 1.0}


# ── Directional probability baselines ────────────────────────────────────────
def uniform_proba(n):
    """Uninformative forecast: P = 1/3 for every class on every bar."""
    return np.full((n, 3), 1.0 / 3.0, dtype=np.float64)


def persistence_proba(dir_state_int):
    """Hard 'next = current' forecast as a one-hot (N, 3) matrix.

    NaN rows where the current state is warmup (-1). Used only for accuracy /
    balanced-accuracy (log-loss is undefined for a one-hot that is ever wrong).
    """
    n = len(dir_state_int)
    p = np.full((n, 3), np.nan, dtype=np.float64)
    for t in range(n):
        s = int(dir_state_int[t])
        if s >= 0:
            p[t] = 0.0
            p[t, s] = 1.0
    return p


# ── Trading-signal baselines (feed run_backtest) ─────────────────────────────
def _tradeable(vr):
    """The strategy's universe: Low (0) or Med (1) vol only."""
    return vr in (0, 1)


def _empty_signals(n):
    side = np.full(n, 'flat', dtype=object)
    size = np.zeros(n, dtype=np.float64)
    stop = np.zeros(n, dtype=np.float64)
    return side, size, stop


def persistence_momentum_signals(dir_state_int, oos_vol_rank, cfg):
    """Trade the current directional regime: long in bull, short in bear, flat in noise.

    This is the trading analogue of the persistence forecast — it isolates how much
    of the strategy's PnL is just "ride the sticky regime" versus the Markov model.
    """
    n = len(oos_vol_rank)
    side, size, stop = _empty_signals(n)
    for t in range(n):
        vr = int(oos_vol_rank[t])
        if not _tradeable(vr):
            continue
        s = int(dir_state_int[t])
        if s == 0:
            side[t] = 'long'
        elif s == 1:
            side[t] = 'short'
        else:
            continue
        size[t] = cfg['base_size_eth'] * VOL_SIZE_MULT[vr]
        stop[t] = cfg['atr_mult_low_vol']
    return side, size, stop


def ma_crossover_signals(close, oos_vol_rank, cfg, fast=10, slow=50):
    """Classic fast/slow simple-moving-average crossover, causal.

    SMA at bar t uses close[:t+1] only, so the signal read at close[t] and executed
    at open[t+1] involves no look-ahead. Restricted to the strategy's vol universe.
    """
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    sma_f = _causal_sma(close, fast)
    sma_s = _causal_sma(close, slow)
    side, size, stop = _empty_signals(n)
    for t in range(n):
        vr = int(oos_vol_rank[t])
        if not _tradeable(vr):
            continue
        if np.isnan(sma_f[t]) or np.isnan(sma_s[t]):
            continue
        if sma_f[t] > sma_s[t]:
            side[t] = 'long'
        elif sma_f[t] < sma_s[t]:
            side[t] = 'short'
        else:
            continue
        size[t] = cfg['base_size_eth'] * VOL_SIZE_MULT[vr]
        stop[t] = cfg['atr_mult_low_vol']
    return side, size, stop


def _causal_sma(x, window):
    """Trailing simple moving average; NaN until `window` observations exist."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if window <= 0 or window > len(x):
        return out
    csum = np.cumsum(x)
    out[window - 1] = csum[window - 1] / window
    out[window:] = (csum[window:] - csum[:-window]) / window
    return out


def random_signals(model_side, oos_vol_rank, cfg, rng):
    """Random long/short/flat matched to the model's own trade frequency.

    On each tradeable bar we draw a side from the empirical {long, short, flat}
    distribution of the model's signals (over the same universe). Repeated across
    many seeds this forms a null distribution of returns: it asks whether the
    model's *timing* beats coin-flips that trade equally often.
    """
    n = len(oos_vol_rank)
    tradeable = np.array([_tradeable(int(v)) for v in oos_vol_rank])
    # Empirical side mix of the model over the tradeable universe.
    ms = np.asarray(model_side, dtype=object)[tradeable]
    if len(ms) == 0:
        return _empty_signals(n)
    p_long = float(np.mean(ms == 'long'))
    p_short = float(np.mean(ms == 'short'))
    p_flat = max(0.0, 1.0 - p_long - p_short)
    probs = np.array([p_long, p_short, p_flat])

    side, size, stop = _empty_signals(n)
    idx = np.where(tradeable)[0]
    draws = rng.choice(['long', 'short', 'flat'], size=len(idx), p=probs)
    for j, t in enumerate(idx):
        d = draws[j]
        if d == 'flat':
            continue
        side[t] = d
        vr = int(oos_vol_rank[t])
        size[t] = cfg['base_size_eth'] * VOL_SIZE_MULT[vr]
        stop[t] = cfg['atr_mult_low_vol']
    return side, size, stop
