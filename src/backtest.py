"""Bar-by-bar causal backtester. Corresponds to backtest_3.ipynb cell 11.

Strict per-bar ordering for t in [1, N):
  A. Pending exit  at open[t]  (set at close[t-1])
  B. Pending entry at open[t]  (after exit clears)
  C. Stop hit intrabar
  D. Trailing stop update (S/R ratchet, causal — uses only closed bars)
  E. Read signal[t] -> set pending for t+1
  F. Record equity = cash + mark-to-market

PnL = sign*(exit-entry)*size - size*(entry+exit)*TOTAL_COST
"""

import numpy as np
import pandas as pd

from config import TOTAL_COST


def _unreal(pos, ep, px, sz):
    if pos == 'long':  return  px*sz
    if pos == 'short': return -px*sz
    return 0.0


def _pnl(pos, ep, xp, sz, cost=TOTAL_COST):
    sign = 1 if pos == 'long' else -1
    return sign*(xp-ep)*sz - sz*(ep+xp)*cost


def _entry_cash(pos, op, sz, cost=TOTAL_COST):
    if pos == 'long':  return -op*sz*(1+cost)
    if pos == 'short': return  op*sz*(1-cost)
    return 0.0


def _exit_cash(pos, xp, sz, cost=TOTAL_COST):
    if pos == 'long':  return  xp*sz*(1-cost)
    if pos == 'short': return -xp*sz*(1+cost)
    return 0.0


def run_backtest(open_, high, low, close, atr_arr, dir_states,
                 oos_vol_rank, oos_p_bull, oos_p_bear,
                 signal_side, signal_size, signal_stop_mult, cfg, verbose=True):
    """Execute the strategy. Returns (trades_df, equity_arr)."""
    N = len(close)
    LOOKBACK = cfg['sr_lookback']
    TRAIL_BUF = cfg['sr_buffer_atr']
    ALLOW_REV = cfg['allow_reverse']
    # Transaction cost per side. Defaults to the config-level TOTAL_COST so
    # existing callers are behavior-identical; the Phase 3 cost sweep overrides
    # it via cfg['total_cost'] to trace performance vs. friction.
    cost = cfg.get('total_cost', TOTAL_COST)

    cash = cfg['init_capital']
    position = None; size_eth = 0.0; entry_price = 0.0; stop_price = 0.0; entry_bar = 0
    entry_dir_regime = None; entry_vol_rank = -1; entry_p_bull = 0.0; entry_p_bear = 0.0
    pending_exit = False; pending_entry_side = None
    pending_entry_size = 0.0; pending_entry_stop_mult = 0.0

    equity_arr = np.full(N, np.nan, dtype=np.float64)
    equity_arr[0] = cash
    trades = []

    for t in range(1, N):
        o = open_[t]; h = high[t]; l = low[t]; c = close[t]; atr = atr_arr[t]
        if np.isnan(atr):
            equity_arr[t] = cash + _unreal(position, entry_price, c, size_eth)
            continue

        # A. Exit
        if pending_exit and position is not None:
            pnl = _pnl(position, entry_price, o, size_eth, cost)
            cash += _exit_cash(position, o, size_eth, cost)
            trades.append({'entry_bar': entry_bar, 'exit_bar': t, 'side': position,
                'size_eth': size_eth, 'entry_price': entry_price, 'exit_price': o,
                'pnl': pnl, 'bars_held': t-entry_bar, 'exit_reason': 'signal',
                'dir_regime': entry_dir_regime, 'vol_rank': entry_vol_rank,
                'p_bull': entry_p_bull, 'p_bear': entry_p_bear})
            position = None; size_eth = 0.0; pending_exit = False

        # B. Entry
        if pending_entry_side is not None and position is None:
            position = pending_entry_side; size_eth = pending_entry_size
            entry_price = o; entry_bar = t; mult = pending_entry_stop_mult
            # Use atr[t-1]: bar t not yet closed at open[t] -> atr[t] would be lookahead
            ae = atr_arr[t-1] if not np.isnan(atr_arr[t-1]) else atr
            cash += _entry_cash(position, o, size_eth, cost)
            stop_price = entry_price - mult*ae if position == 'long' else entry_price + mult*ae
            entry_dir_regime = dir_states[t-1]
            entry_vol_rank = int(oos_vol_rank[t-1])
            entry_p_bull = float(oos_p_bull[t-1]) if not np.isnan(oos_p_bull[t-1]) else 0.0
            entry_p_bear = float(oos_p_bear[t-1]) if not np.isnan(oos_p_bear[t-1]) else 0.0
            pending_entry_side = None

        # C. Stop hit intrabar
        if position is not None:
            if   position == 'long'  and l <= stop_price: xp = min(stop_price, o); hit = True
            elif position == 'short' and h >= stop_price: xp = max(stop_price, o); hit = True
            else: hit = False
            if hit:
                pnl = _pnl(position, entry_price, xp, size_eth, cost)
                cash += _exit_cash(position, xp, size_eth, cost)
                trades.append({'entry_bar': entry_bar, 'exit_bar': t, 'side': position,
                    'size_eth': size_eth, 'entry_price': entry_price, 'exit_price': xp,
                    'pnl': pnl, 'bars_held': t-entry_bar, 'exit_reason': 'stop',
                    'dir_regime': entry_dir_regime, 'vol_rank': entry_vol_rank,
                    'p_bull': entry_p_bull, 'p_bear': entry_p_bear})
                position = None; size_eth = 0.0; pending_exit = False

        # D. Trailing stop update (causal: uses current bar's closed OHLC)
        if position is not None:
            lb = max(0, t - LOOKBACK + 1)
            if position == 'long':
                new_stop = float(np.min(low[lb:t+1])) - TRAIL_BUF*atr
                stop_price = max(stop_price, new_stop)    # ratchet UP only
            else:
                new_stop = float(np.max(high[lb:t+1])) + TRAIL_BUF*atr
                stop_price = min(stop_price, new_stop)    # ratchet DOWN only

        # E. Read signal -> pending for t+1
        ss = signal_side[t]; sz = signal_size[t]; sm = signal_stop_mult[t]
        if position is not None:
            if ss != position:
                pending_exit = True
                if ALLOW_REV and ss in ('long', 'short'):
                    pending_entry_side = ss; pending_entry_size = sz; pending_entry_stop_mult = sm
                else:
                    pending_entry_side = None
        else:
            if ss in ('long', 'short'):
                pending_entry_side = ss; pending_entry_size = sz; pending_entry_stop_mult = sm
            else:
                pending_entry_side = None

        # F. Equity
        equity_arr[t] = cash + _unreal(position, entry_price, c, size_eth)

    # Close any open position at last bar
    if position is not None:
        xp = close[-1]
        pnl = _pnl(position, entry_price, xp, size_eth, cost)
        cash += _exit_cash(position, xp, size_eth, cost)
        trades.append({'entry_bar': entry_bar, 'exit_bar': N-1, 'side': position,
            'size_eth': size_eth, 'entry_price': entry_price, 'exit_price': xp,
            'pnl': pnl, 'bars_held': N-1-entry_bar, 'exit_reason': 'eod',
            'dir_regime': entry_dir_regime, 'vol_rank': entry_vol_rank,
            'p_bull': entry_p_bull, 'p_bear': entry_p_bear})
        equity_arr[-1] = cash

    trades_df = pd.DataFrame(trades)
    if verbose:
        fv = equity_arr[~np.isnan(equity_arr)][-1] if (~np.isnan(equity_arr)).any() else cash
        print(f'Done. Trades: {len(trades_df)} | Final equity: ${fv:,.2f}')
        if len(trades_df) > 0:
            print(f'Exit reasons: {trades_df["exit_reason"].value_counts().to_dict()}')

    return trades_df, equity_arr
