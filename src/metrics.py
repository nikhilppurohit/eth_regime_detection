"""Performance metrics and buy-and-hold benchmark.

NOTE on `markov_accuracy`: the directional labels are highly persistent (sticky
hysteresis states), so raw next-state accuracy is inflated by autocorrelation — a
trivial "next = current" predictor scores similarly high. This metric is retained
for parity with the original notebook but is NOT a valid measure of predictive
skill. It is retained only so the headline table can show the illusion alongside
the honest numbers; `src/skill.py` and `run_evaluation.py` supersede it with
persistence-relative metrics (log-loss, Brier score, balanced accuracy).
"""

import numpy as np
import pandas as pd


def _r(x, d=3):
    try:
        return round(float(x), d)
    except Exception:
        return None


def compute_metrics(equity_arr, trades_df, df_index, dir_state_int,
                    oos_p_bull, oos_p_bear, oos_p_noise,
                    oos_vol_rank, oos_vol_pred, vol_vals, cfg):
    """Return (metrics dict, pnl_by_regime, pnl_by_vol, monthly_returns)."""
    N = len(equity_arr)
    eq = pd.Series(equity_arr, index=df_index).dropna()
    init_cap = cfg['init_capital']
    final_eq = float(eq.iloc[-1])
    n_years = len(eq) / cfg['bars_per_year']

    total_ret_pct = (final_eq/init_cap - 1)*100
    cagr = ((final_eq/init_cap)**(1/max(n_years, 1e-9)) - 1)*100
    hr = eq.pct_change().dropna()
    sharpe = float(hr.mean()/hr.std()*np.sqrt(cfg['bars_per_year'])) if hr.std() > 0 else 0.0
    dhr = hr[hr < 0]; dsig = float(dhr.std()) if len(dhr) > 1 else 1e-9
    sortino = float(hr.mean()/dsig*np.sqrt(cfg['bars_per_year']))

    peak_arr = eq.cummax(); dd_arr = (eq-peak_arr)/peak_arr
    max_dd_pct = float(dd_arr.min()*100)
    trough_iloc = int(dd_arr.argmin()); trough_date = eq.index[trough_iloc]
    pv = float(peak_arr.iloc[trough_iloc])
    pre = eq.iloc[:trough_iloc+1]
    pk_iloc = int(np.where(pre.values >= pv)[0][-1])
    dd_start = eq.index[pk_iloc]; dd_dur = (trough_date-dd_start).days

    n_trades = len(trades_df)
    pnl_regime = pd.DataFrame(); pnl_vol = pd.DataFrame(); mr = pd.Series(dtype=float)
    if n_trades > 0:
        wins = trades_df[trades_df['pnl'] > 0]; losses = trades_df[trades_df['pnl'] <= 0]
        nw = len(wins); nl = len(losses)
        prob_profit = nw/n_trades; prob_loss = nl/n_trades
        ev = float(trades_df['pnl'].mean())
        gp = float(wins['pnl'].sum()) if nw > 0 else 0.0
        gl = abs(float(losses['pnl'].sum())) if nl > 0 else 1e-9
        pf = gp/max(gl, 1e-9)
        aw = float(wins['pnl'].mean()) if nw > 0 else 0.0
        al = float(losses['pnl'].mean()) if nl > 0 else 0.0
        mxw = float(wins['pnl'].max()) if nw > 0 else 0.0
        mxl = float(losses['pnl'].min()) if nl > 0 else 0.0
        sr_r = float((trades_df['exit_reason'] == 'stop').mean()*100)
        abh = float(trades_df['bars_held'].mean())
        n_long = int((trades_df['side'] == 'long').sum())
        n_short = int((trades_df['side'] == 'short').sum())
        pnl_regime = (trades_df.groupby('dir_regime')['pnl']
                      .agg(total='sum', mean='mean', n='count', wr=lambda x: (x > 0).mean())
                      .round(2))
        vr_map = {0: 'Low', 1: 'Med', 2: 'High', -1: 'WarmUp'}
        trades_df = trades_df.copy()
        trades_df['vrl'] = trades_df['vol_rank'].map(vr_map)
        pnl_vol = (trades_df.groupby('vrl')['pnl']
                   .agg(total='sum', mean='mean', n='count', wr=lambda x: (x > 0).mean())
                   .round(2))
        eq_m = eq.resample('ME').last(); mr = eq_m.pct_change().dropna()*100
    else:
        prob_profit = prob_loss = ev = pf = aw = al = mxw = mxl = sr_r = abh = 0.0
        n_long = n_short = 0

    # Markov accuracy (persistence-inflated — see module docstring)
    actual_next = np.roll(dir_state_int, -1)
    markov_valid = (~np.isnan(oos_p_bull)) & (actual_next >= 0)
    markov_valid[-1] = False
    pred_state_mk = np.full(N, -1, dtype=int)
    vi = np.where(markov_valid)[0]
    if len(vi) > 0:
        pm = np.column_stack([oos_p_bull, oos_p_bear, oos_p_noise])
        pred_state_mk[vi] = np.argmax(pm[vi], axis=1)
    mk_acc = (float((pred_state_mk[markov_valid] == actual_next[markov_valid]).mean())
              if markov_valid.sum() > 0 else np.nan)
    mk_acc_r = {}
    for s, nm in [(0, 'bull'), (1, 'bear'), (2, 'noise')]:
        ms_mask = markov_valid & (actual_next == s)
        mk_acc_r[nm] = float((pred_state_mk[ms_mask] == s).mean()) if ms_mask.sum() > 0 else np.nan

    vv = (oos_vol_rank >= 0) & (~np.isnan(vol_vals))
    if vv.sum() > 0:
        ae = np.abs(oos_vol_pred[vv]-vol_vals[vv])
        vol_mae = float(ae.mean()); vol_rmse = float(np.sqrt((ae**2).mean()))
    else:
        vol_mae = vol_rmse = np.nan

    metrics = {
        'total_return_pct': _r(total_ret_pct, 2),
        'cagr_pct': _r(cagr, 2),
        'sharpe': _r(sharpe),
        'sortino': _r(sortino),
        'max_drawdown_pct': _r(max_dd_pct, 2),
        'max_dd_start': str(dd_start.date()),
        'max_dd_trough': str(trough_date.date()),
        'max_dd_days': int(dd_dur),
        'final_equity': _r(final_eq, 2),
        'n_years': _r(n_years, 3),
        'total_trades': n_trades,
        'long_trades': n_long,
        'short_trades': n_short,
        'prob_profit': _r(prob_profit),
        'prob_loss': _r(prob_loss),
        'expected_value_per_trade': _r(ev, 2),
        'profit_factor': _r(pf),
        'avg_win': _r(aw, 2),
        'avg_loss': _r(al, 2),
        'max_win': _r(mxw, 2),
        'max_loss': _r(mxl, 2),
        'avg_bars_held': _r(abh, 1),
        'stop_out_rate_pct': _r(sr_r, 1),
        'markov_accuracy': _r(mk_acc),          # persistence-inflated (see docstring)
        'markov_acc_bull': _r(mk_acc_r.get('bull', np.nan)),
        'markov_acc_bear': _r(mk_acc_r.get('bear', np.nan)),
        'markov_acc_noise': _r(mk_acc_r.get('noise', np.nan)),
        'vol_hmm_mae': _r(vol_mae, 6),
        'vol_hmm_rmse': _r(vol_rmse, 6),
    }
    return metrics, pnl_regime, pnl_vol, mr


def basic_perf(equity_arr, trades_df, df_index, cfg):
    """Lightweight performance summary for baseline strategies (Phase 2).

    Unlike `compute_metrics`, this needs no model forecasts — it derives everything
    from the equity curve and trade log, so it can score the persistence-momentum,
    MA-crossover and random baselines that share `run_backtest` but have no Markov
    probabilities. Returns total return / CAGR / Sharpe / Sortino / MaxDD / trades.
    """
    eq = pd.Series(equity_arr, index=df_index).dropna()
    init_cap = cfg['init_capital']
    final_eq = float(eq.iloc[-1])
    n_years = len(eq) / cfg['bars_per_year']
    hr = eq.pct_change().dropna()
    sharpe = float(hr.mean()/hr.std()*np.sqrt(cfg['bars_per_year'])) if hr.std() > 0 else 0.0
    dhr = hr[hr < 0]; dsig = float(dhr.std()) if len(dhr) > 1 else 1e-9
    sortino = float(hr.mean()/dsig*np.sqrt(cfg['bars_per_year']))
    peak = eq.cummax(); max_dd = float(((eq-peak)/peak).min()*100)
    n_trades = 0 if trades_df is None else len(trades_df)
    return {
        'total_return_pct': _r((final_eq/init_cap - 1)*100, 2),
        'cagr_pct': _r(((final_eq/init_cap)**(1/max(n_years, 1e-9)) - 1)*100, 2),
        'sharpe': _r(sharpe),
        'sortino': _r(sortino),
        'max_drawdown_pct': _r(max_dd, 2),
        'final_equity': _r(final_eq, 2),
        'total_trades': n_trades,
    }


def buy_hold_benchmark(close, oos_mask, df_index, cfg):
    """Buy-and-hold ETH from the first OOS bar (no lookahead). Returns a dict."""
    N = len(close)
    init_cap = cfg['init_capital']
    first_oos_idx = int(np.where(oos_mask)[0][0])
    bnh_entry_price = close[first_oos_idx]
    bnh_shares = init_cap / bnh_entry_price
    bnh_eq = pd.Series(bnh_shares * close, index=df_index)
    bnh_eq.iloc[:first_oos_idx] = np.nan

    bnh_final = float(bnh_eq.dropna().iloc[-1])
    bnh_n_years = (N - first_oos_idx) / cfg['bars_per_year']
    bnh_ret_pct = (bnh_final/init_cap - 1)*100
    bnh_cagr = ((bnh_final/init_cap)**(1/max(bnh_n_years, 1e-9)) - 1)*100
    bnh_r = bnh_eq.pct_change().dropna()
    bnh_sharpe = (float(bnh_r.mean()/bnh_r.std()*np.sqrt(cfg['bars_per_year']))
                  if bnh_r.std() > 0 else 0.0)
    bnh_dhr = bnh_r[bnh_r < 0]; bnh_dsig = float(bnh_dhr.std()) if len(bnh_dhr) > 1 else 1e-9
    bnh_sortino = float(bnh_r.mean()/bnh_dsig*np.sqrt(cfg['bars_per_year']))
    bnh_peak = bnh_eq.cummax(); bnh_dd = (bnh_eq-bnh_peak)/bnh_peak
    bnh_max_dd = float(bnh_dd.min()*100)

    return {
        'bnh_entry_price': _r(bnh_entry_price, 2),
        'bnh_entry_date': str(df_index[first_oos_idx].date()),
        'bnh_total_return_pct': _r(bnh_ret_pct, 2),
        'bnh_cagr_pct': _r(bnh_cagr, 2),
        'bnh_sharpe': _r(bnh_sharpe),
        'bnh_sortino': _r(bnh_sortino),
        'bnh_max_drawdown_pct': _r(bnh_max_dd, 2),
    }, bnh_eq
