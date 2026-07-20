"""Single source of truth for all strategy/model hyperparameters.

These values are frozen: the model structure and features are held fixed across the
whole study so that later analyses vary only one thing at a time. The threshold and
cost sensitivity work in `run_robustness.py` sweeps `long_threshold`, `short_threshold`
and the cost terms without touching anything else, and re-selects thresholds honestly
under a nested walk-forward.
"""

CFG = {
    # Data — full Binance history (2017-08-17 → 2025-12-12). The original 5-year
    # study used 'ETHUSDT_4h_2020-12-12_to_2025-12-12.csv'; point back to reproduce it.
    'data_path':         'historical_data/ETHUSDT_4h_2017-08-17_to_2025-12-12.csv',
    'bars_per_year':     2190,            # 4h bars: 8760 / 4 = 2190
    # Volatility HMM
    'vol_window':        168,             # 7 days of 1h bars
    'log_scale':         True,
    'hmm_states':        3,
    'hmm_n_iter':        200,
    'hmm_tol':           1e-5,
    'hmm_random_state':  42,
    # Walk-forward
    'train_window':      2000,            # ~83 days
    'step_size':         168,             # 7 days per fold
    # Higher-order Markov
    'markov_order':      3,
    'markov_n_states':   3,
    'markov_laplace':    1.0,
    'markov_min_count':  1,
    # ADX + Choppiness
    'adx_period':        14,
    'chop_period':       14,
    'trend_on':          0.60,
    'trend_off':         0.42,
    'range_on':          0.35,
    'range_off':         0.50,
    # ATR
    'atr_period':        14,
    # Signal thresholds (separate long/short)
    'signal_threshold':  0.60,            # default / fallback
    'long_threshold':    0.65,            # longs require higher conviction
    'short_threshold':   0.60,            # shorts at 0.60
    'base_size_eth':     1.0,
    # Stop multipliers (high-vol no longer traded)
    'atr_mult_high_vol': 2.5,             # kept for reference, unused
    'atr_mult_low_vol':  1.5,
    'sr_lookback':       50,              # ~8 days
    'sr_buffer_atr':     0.3,
    # Costs
    'fee_per_side':      0.00006,
    'slippage_per_side': 0.00002,
    # Capital
    'init_capital':      10_000.0,
    'allow_reverse':     True,
}

# Total round-trip-per-side transaction cost (fee + slippage) = 0.00008 per side.
TOTAL_COST = CFG['fee_per_side'] + CFG['slippage_per_side']
