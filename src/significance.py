"""Bootstrap confidence intervals for the strategy's risk-adjusted performance.

A single point estimate of Sharpe 0.90 says nothing about whether the edge is
distinguishable from noise. Because per-bar returns are serially correlated (trends,
volatility clustering), a plain i.i.d. bootstrap understates the uncertainty. We use
the **stationary bootstrap** of Politis & Romano (1994): resample blocks of random
(geometric) length, which preserves short-range dependence while producing a valid
sampling distribution for the annualized Sharpe and CAGR.

Reported: the point estimate, a percentile confidence interval, and the bootstrap
probability that the statistic exceeds zero.
"""

import numpy as np


def oos_returns(equity_arr, df_index):
    """Per-bar simple returns over the out-of-sample (non-NaN equity) window."""
    import pandas as pd
    eq = pd.Series(equity_arr, index=df_index).dropna()
    return eq.pct_change().dropna().to_numpy()


def _stationary_bootstrap_sample(returns, block_mean_len, rng):
    """One stationary-bootstrap resample of the same length as `returns`.

    Start at a random index; with probability p = 1/block_mean_len begin a new
    block at a fresh random index, otherwise advance by one (wrapping around).
    """
    n = len(returns)
    p = 1.0 / block_mean_len
    out = np.empty(n, dtype=np.float64)
    i = rng.integers(n)
    for k in range(n):
        out[k] = returns[i]
        if rng.random() < p:
            i = rng.integers(n)
        else:
            i = (i + 1) % n
    return out


def _sharpe(returns, bars_per_year):
    s = returns.std()
    if s <= 0:
        return 0.0
    return float(returns.mean() / s * np.sqrt(bars_per_year))


def _cagr(returns, bars_per_year):
    growth = float(np.prod(1.0 + returns))
    if growth <= 0:
        return -100.0
    years = len(returns) / bars_per_year
    return float((growth ** (1.0 / max(years, 1e-9)) - 1.0) * 100.0)


def bootstrap_performance(returns, bars_per_year, block_mean_len=10,
                          n_boot=5000, alpha=0.05, seed=42):
    """Stationary-bootstrap CIs for annualized Sharpe and CAGR.

    Returns a dict with, for each statistic, the point estimate on the observed
    series, the (alpha/2, 1-alpha/2) percentile interval, and P(stat > 0).
    """
    returns = np.asarray(returns, dtype=np.float64)
    rng = np.random.default_rng(seed)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)

    sharpes = np.empty(n_boot)
    cagrs = np.empty(n_boot)
    for b in range(n_boot):
        sample = _stationary_bootstrap_sample(returns, block_mean_len, rng)
        sharpes[b] = _sharpe(sample, bars_per_year)
        cagrs[b] = _cagr(sample, bars_per_year)

    def _summ(dist, point):
        return {
            'point': round(float(point), 4),
            'ci_low': round(float(np.percentile(dist, lo_q)), 4),
            'ci_high': round(float(np.percentile(dist, hi_q)), 4),
            'p_gt_0': round(float(np.mean(dist > 0)), 4),
        }

    return {
        'method': 'stationary_bootstrap',
        'block_mean_len': block_mean_len,
        'n_boot': n_boot,
        'confidence': round(1 - alpha, 3),
        'n_returns': int(len(returns)),
        'sharpe': _summ(sharpes, _sharpe(returns, bars_per_year)),
        'cagr_pct': _summ(cagrs, _cagr(returns, bars_per_year)),
        '_sharpe_dist': sharpes,   # kept for plotting; drop before JSON dump
    }
