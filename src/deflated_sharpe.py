"""Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado, 2014).

A single Sharpe estimate is a random variable; when it is also the *best* of many
configurations tried, it is upward-biased by the search itself. Two corrections:

* **Probabilistic Sharpe Ratio (PSR)** — P(true SR > benchmark) given the track-record
  length and the return distribution's skew/kurtosis. It penalises short samples and
  fat-tailed / negatively-skewed returns (a Sharpe from few, lumpy observations is less
  trustworthy than the same Sharpe from many well-behaved ones).
* **Deflated Sharpe Ratio (DSR)** — PSR whose benchmark is *not* zero but the Sharpe you
  would expect to achieve by luck as the maximum over `K` independent trials. It therefore
  charges the strategy for the multiple testing behind the deployed thresholds.

All Sharpe inputs here are in **per-observation** units (not annualised): the deflation and
non-normality adjustments are defined on the same frequency as the return series and its
sample length `n`. Reference: Bailey, D. & López de Prado, M. (2014), "The Deflated Sharpe
Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
"""

import numpy as np
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def sharpe_per_bar(returns):
    """Non-annualised Sharpe of a return series (mean / std). 0 if degenerate."""
    returns = np.asarray(returns, dtype=np.float64)
    s = returns.std(ddof=1)
    return float(returns.mean() / s) if s > 0 else 0.0


def probabilistic_sharpe_ratio(sr, sr_benchmark, n, skew, kurt):
    """P(true SR > sr_benchmark) for an estimated per-bar Sharpe `sr`.

    `n` = number of returns, `skew`/`kurt` = sample skewness and **non-excess**
    kurtosis of the returns (normal → kurt = 3). Uses the standard PSR estimator

        PSR = Φ( (sr − sr_benchmark)·√(n − 1) / √(1 − skew·sr + ((kurt − 1)/4)·sr²) ).
    """
    if n < 2:
        return float('nan')
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0:
        return float('nan')
    z = (sr - sr_benchmark) * np.sqrt(n - 1.0) / np.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(sr_trials_std, n_trials):
    """Expected maximum per-bar Sharpe under the null (all true SR = 0).

    The benchmark SR0 that `n_trials` independent zero-skill strategies would reach by
    luck, given the cross-trial dispersion `sr_trials_std` of their Sharpe estimates
    (Bailey–López de Prado, eq. for E[max]):

        SR0 = sr_trials_std · [ (1 − γ)·Φ⁻¹(1 − 1/K) + γ·Φ⁻¹(1 − 1/(K·e)) ].
    """
    if n_trials < 2 or sr_trials_std <= 0:
        return 0.0
    g = EULER_MASCHERONI
    q1 = norm.ppf(1.0 - 1.0 / n_trials)
    q2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sr_trials_std * ((1.0 - g) * q1 + g * q2))


def deflated_sharpe_ratio(sr_hat, sr_trials, n, skew, kurt):
    """Deflated Sharpe Ratio for the deployed config amongst `len(sr_trials)` trials.

    `sr_hat` and every entry of `sr_trials` are per-bar Sharpes; `n`, `skew`, `kurt`
    describe the deployed config's return series. Returns a dict with the deflation
    benchmark SR0, the trial dispersion, the standard PSR (vs 0) and the DSR (PSR vs SR0).
    """
    sr_trials = np.asarray(sr_trials, dtype=np.float64)
    k = int(len(sr_trials))
    sr_std = float(sr_trials.std(ddof=1)) if k > 1 else 0.0
    sr0 = expected_max_sharpe(sr_std, k)
    return {
        'sr_hat': round(float(sr_hat), 6),
        'n_trials': k,
        'sr_trials_std': round(sr_std, 6),
        'sr0_benchmark': round(sr0, 6),
        'psr_vs_0': round(probabilistic_sharpe_ratio(sr_hat, 0.0, n, skew, kurt), 6),
        'dsr': round(probabilistic_sharpe_ratio(sr_hat, sr0, n, skew, kurt), 6),
        'n_returns': int(n),
        'skew': round(float(skew), 6),
        'kurt': round(float(kurt), 6),
    }
