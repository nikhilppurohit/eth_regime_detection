"""ETH/USDT regime-detection strategy — modular pipeline.

Each module corresponds to one stage of the original `legacy/backtest_3.ipynb`:
    data        -> load OHLCV
    features    -> Garman-Klass vol, ADX, Choppiness, ATR, hysteresis direction labels
    hmm         -> from-scratch 3-state Gaussian HMM (EM)
    markov      -> higher-order Markov chain with backoff
    walkforward -> causal walk-forward engine fitting both models per fold
    signals     -> regime probabilities + vol rank -> long/short/flat signals
    backtest    -> bar-by-bar causal executor with costs, stops, S/R trailing
    metrics     -> performance + buy-and-hold benchmark
    plots       -> matplotlib figures
"""
