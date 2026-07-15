"""White's Reality Check and Hansen's SPA test for data-snooping.

When the best of `K` searched configurations is reported, its performance is biased by
the search. These tests ask the family-wise question directly: *is the best strategy's
mean return significant once we account for having tried all K?* The null is that no
strategy beats the benchmark (here: doing nothing, i.e. zero return).

* **White's Reality Check (RC)** — Bootstrap Reality Check (White, 2000). Statistic
  `V = max_k √T · f̄_k`, with `f̄_k` the mean per-bar excess return of strategy `k`.
  The stationary block bootstrap re-centres each strategy on its own mean, so the
  bootstrap distribution of `max_k √T·(f̄_k* − f̄_k)` approximates the null of the max.
* **Hansen's SPA (Superior Predictive Ability)** — Hansen (2005). Studentises each
  strategy by its bootstrap standard error and re-centres with the "consistent" rule
  (strategies too far below zero relative to their SE are treated as uninformative and
  excluded from the null max), which restores power that RC loses to poor strategies.

Both share one joint stationary-bootstrap loop that resamples *bar indices* (rows), so
serial dependence and cross-strategy correlation are preserved. Reuses the Politis–Romano
sampler from `src/significance.py`.
"""

import numpy as np

from .significance import _stationary_bootstrap_sample


def _block_bootstrap_indices(n, block_mean_len, rng):
    """One stationary-bootstrap resample of the row indices 0..n-1."""
    idx = _stationary_bootstrap_sample(np.arange(n, dtype=np.float64),
                                       block_mean_len, rng)
    return idx.astype(np.int64)


def reality_check_spa(ret_matrix, block_mean_len=10, n_boot=2000, seed=42):
    """White's RC and Hansen's SPA p-values for the best column of `ret_matrix`.

    `ret_matrix` is (T, K): per-bar excess returns (vs. a do-nothing benchmark) for each
    of K strategies over the same T bars. Returns a dict with both p-values, the winning
    column index, and its per-bar Sharpe/mean for context.
    """
    R = np.asarray(ret_matrix, dtype=np.float64)
    T, K = R.shape
    sqrtT = np.sqrt(T)

    means = R.mean(axis=0)                      # f̄_k
    stds = R.std(axis=0, ddof=1)
    # Per-strategy standard error of √T·mean, estimated once by the bootstrap below.
    v_obs = sqrtT * means                       # observed √T·f̄_k
    best = int(np.argmax(means))
    rc_stat = float(v_obs.max())

    # Bootstrap the null distribution of the (re-centred) maximum.
    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_boot, K), dtype=np.float64)
    for b in range(n_boot):
        idx = _block_bootstrap_indices(T, block_mean_len, rng)
        boot_means[b] = R[idx].mean(axis=0)

    # Bootstrap SE of √T·f̄_k (used to studentise for SPA).
    se = sqrtT * boot_means.std(axis=0, ddof=1)
    se = np.where(se > 0, se, np.inf)

    # White's RC: re-centre each strategy on its own mean; null max of √T·(f̄* − f̄).
    rc_null = (sqrtT * (boot_means - means[None, :])).max(axis=1)
    rc_p = float(np.mean(rc_null >= rc_stat))

    # Hansen's SPA (consistent variant): studentise, and drop strategies whose mean is
    # too far below zero (worse than −√(2·loglogT/T)·se-scale) from the null max.
    spa_stat = float(np.max(v_obs / se))
    thresh = -np.sqrt(2.0 * np.log(np.log(max(T, 3)))) * (se / sqrtT)  # per-strategy floor on f̄_k
    keep = means >= thresh                                             # informative strategies
    centered = sqrtT * (boot_means - means[None, :]) / se[None, :]
    centered = np.where(keep[None, :], centered, -np.inf)
    spa_null = centered.max(axis=1)
    spa_p = float(np.mean(spa_null >= spa_stat))

    return {
        'n_strategies': K,
        'n_bars': T,
        'block_mean_len': block_mean_len,
        'n_boot': n_boot,
        'best_col': best,
        'best_mean_ret': round(float(means[best]), 8),
        'best_sharpe_per_bar': round(float(means[best] / stds[best]) if stds[best] > 0 else 0.0, 6),
        'reality_check_stat': round(rc_stat, 6),
        'reality_check_pvalue': round(rc_p, 6),
        'spa_stat': round(spa_stat, 6),
        'spa_pvalue': round(spa_p, 6),
        'n_kept_spa': int(keep.sum()),
    }
