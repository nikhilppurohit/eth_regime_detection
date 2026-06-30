"""Signal generation. Corresponds to backtest_3.ipynb cell 10.

Converts the OOS Markov probabilities and vol regime into long/short/flat signals
with probability- and volatility-scaled position sizes. The high-vol regime
(vol_rank == 2) is skipped entirely (was net-negative in earlier versions), and
longs require higher conviction (0.65) than shorts (0.60).
"""

from collections import Counter

import numpy as np

# Vol-scaled position size multipliers.
#   Low vol (vr=0): 1.5x base — amplify best-performing regime
#   Med vol (vr=1): 1.0x base — normal sizing
#   High vol (vr=2): not traded (guarded below)
VOL_SIZE_MULT = {0: 1.5, 1: 1.0}


def build_signals(oos_vol_rank, oos_p_bull, oos_p_bear, cfg, verbose=True):
    """Return (signal_side, signal_size, signal_stop_mult) arrays of length N."""
    N = len(oos_vol_rank)
    LONG_THRESH = cfg['long_threshold']    # 0.65
    SHORT_THRESH = cfg['short_threshold']  # 0.60
    BASE = cfg['base_size_eth']

    signal_side = np.full(N, 'flat', dtype=object)
    signal_size = np.zeros(N, dtype=np.float64)
    signal_stop_mult = np.zeros(N, dtype=np.float64)

    for t in range(N):
        vr = int(oos_vol_rank[t])
        pb = oos_p_bull[t]
        pe = oos_p_bear[t]
        # Skip warmup, missing probability, or high-vol regime.
        if vr < 0 or np.isnan(pb) or vr == 2:
            continue

        vol_mult = VOL_SIZE_MULT[vr]        # 1.5 (Low) or 1.0 (Med)
        mult = cfg['atr_mult_low_vol']      # 1.5x ATR — always low/med vol now

        if pb > LONG_THRESH:
            signal_side[t] = 'long'
            signal_size[t] = BASE * pb * vol_mult
            signal_stop_mult[t] = mult
        elif pe > SHORT_THRESH:
            signal_side[t] = 'short'
            signal_size[t] = BASE * pe * vol_mult
            signal_stop_mult[t] = mult

    if verbose:
        cnt = Counter(signal_side)
        for s in ['long', 'short', 'flat']:
            print(f'  {s:5s}: {cnt[s]:,} ({cnt[s]/N*100:.1f}%)')

    return signal_side, signal_size, signal_stop_mult
