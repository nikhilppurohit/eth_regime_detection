"""Is volatility predictable? Honest forecast evaluation of the vol regime.

The directional side of this project has no skill (see src/skill.py). The volatility side
is the positive counterpart, and this module makes that claim testable. Every forecast of
the realized Garman–Klass volatility at bar *t* uses information up to *t-1* only (the same
causal footing as the HMM, which conditions on `feat_shifted = log vol[t-1]`), so the
comparison is apples-to-apples.

Two complementary questions:
  1. **Point-forecast skill** — does the HMM's regime-mean forecast beat naive baselines
     (random-walk / EWMA / rolling / unconditional) on MAE, RMSE and QLIKE? (Realized vol is
     a smoothed series, so persistence is a *strong* baseline — reported honestly.)
  2. **Regime separation** — the actionable part: do the discrete Low/Med/High regimes
     partition *forward* realized vol into cleanly separated, persistent buckets? This is what
     makes the vol regime useful for risk management even where point-forecast gaps are small.

QLIKE = mean( σ²ᵣ/σ²ₚ − ln(σ²ᵣ/σ²ₚ) − 1 ), the standard heteroskedasticity-robust volatility
loss (Patton 2011): unlike MSE it is robust to using a noisy volatility proxy as the target.
"""

import numpy as np
import pandas as pd


# ── Causal volatility baselines (forecast vol[t] from realized vol ≤ t-1) ─────
def persistence_vol(vol_vals):
    """Random-walk forecast: v̂[t] = realized vol[t-1]."""
    out = np.full(len(vol_vals), np.nan)
    out[1:] = vol_vals[:-1]
    return out


def rolling_vol(vol_vals, window):
    """Trailing mean of realized vol over the `window` bars ending at t-1."""
    s = pd.Series(vol_vals)
    return s.shift(1).rolling(window, min_periods=window).mean().to_numpy()


def expanding_vol(vol_vals):
    """Unconditional (expanding) mean of realized vol up to t-1."""
    s = pd.Series(vol_vals)
    return s.shift(1).expanding(min_periods=1).mean().to_numpy()


def ewma_vol(vol_vals, lam=0.94):
    """RiskMetrics-style EWMA applied to the realized-vol series: e[t]=λe[t-1]+(1-λ)v[t-1]."""
    n = len(vol_vals)
    out = np.full(n, np.nan)
    e = np.nan
    for t in range(1, n):
        v = vol_vals[t - 1]
        if np.isnan(v):
            continue
        e = v if np.isnan(e) else lam * e + (1.0 - lam) * v
        out[t] = e
    return out


# ── Losses ───────────────────────────────────────────────────────────────────
def _mae(r, p):
    return float(np.mean(np.abs(r - p)))


def _rmse(r, p):
    return float(np.sqrt(np.mean((r - p) ** 2)))


def _qlike(r, p):
    """Robust volatility loss on variances (σ²); lower is better."""
    r2 = np.clip(r, 1e-12, None) ** 2
    p2 = np.clip(p, 1e-12, None) ** 2
    ratio = r2 / p2
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def score_forecasts(realized, forecasts, extra_mask=None):
    """Score each named forecast against `realized` on a common valid mask.

    `forecasts` maps name -> per-bar array. The mask requires `realized`, every forecast,
    and (optionally) `extra_mask` (e.g. the OOS region) to be valid at the same bars, so all
    predictors are judged on identical observations. Returns a DataFrame indexed by name.
    """
    realized = np.asarray(realized, dtype=float)
    mask = np.isfinite(realized)
    if extra_mask is not None:
        mask &= extra_mask
    for arr in forecasts.values():
        mask &= np.isfinite(np.asarray(arr, dtype=float))

    r = realized[mask]
    rows = {}
    for name, arr in forecasts.items():
        p = np.asarray(arr, dtype=float)[mask]
        rows[name] = {'mae': _mae(r, p), 'rmse': _rmse(r, p),
                      'qlike': _qlike(r, p), 'n_scored': int(mask.sum())}
    df = pd.DataFrame(rows).T[['mae', 'rmse', 'qlike', 'n_scored']]
    if 'persistence' in df.index:
        base = df.loc['persistence', 'qlike']
        df['qlike_skill_vs_persistence'] = 1.0 - df['qlike'] / base
    return df


# ── Regime separation (the actionable evidence) ──────────────────────────────
def regime_separation(vol_rank, vol_vals, horizon=1):
    """Forward realized vol grouped by the predicted vol regime.

    For each bar with a predicted rank (0=Low,1=Med,2=High), take the realized vol `horizon`
    bars ahead. Well-separated, monotone buckets ⇒ the regime label predicts future risk.
    Returns (table DataFrame, summary dict with the High/Low ratio and rank correlation).
    """
    vr = np.asarray(vol_rank)
    fwd = pd.Series(vol_vals).shift(-horizon).to_numpy()
    mask = (vr >= 0) & np.isfinite(fwd)
    labels = {0: 'Low', 1: 'Med', 2: 'High'}
    rows = {}
    for k, name in labels.items():
        m = mask & (vr == k)
        if m.sum() == 0:
            continue
        f = fwd[m]
        rows[name] = {'n': int(m.sum()), 'mean_fwd_vol': float(np.mean(f)),
                      'median_fwd_vol': float(np.median(f)), 'p90_fwd_vol': float(np.percentile(f, 90))}
    table = pd.DataFrame(rows).T
    means = {name: rows[name]['mean_fwd_vol'] for name in rows}
    ratio = (means.get('High', np.nan) / means.get('Low', np.nan)
             if means.get('Low') else np.nan)
    # Spearman-style rank correlation between predicted rank and forward vol.
    rk = vr[mask].astype(float)
    corr = float(np.corrcoef(pd.Series(rk).rank(), pd.Series(fwd[mask]).rank())[0, 1])
    return table, {'high_low_ratio': round(ratio, 3) if ratio == ratio else None,
                   'rank_corr_fwd_vol': round(corr, 4),
                   'monotone': bool(means.get('Low', np.inf) <= means.get('Med', np.inf)
                                    <= means.get('High', -np.inf))}


def stickiness(vol_rank):
    """P(rank[t] == rank[t-1]) over predicted bars, and the per-rank persistence rates."""
    vr = np.asarray(vol_rank)
    m = (vr[1:] >= 0) & (vr[:-1] >= 0)
    cur, prev = vr[1:][m], vr[:-1][m]
    overall = float(np.mean(cur == prev)) if m.sum() else np.nan
    per = {}
    for k, name in {0: 'Low', 1: 'Med', 2: 'High'}.items():
        mk = prev == k
        per[name] = float(np.mean(cur[mk] == k)) if mk.sum() else np.nan
    return {'overall': round(overall, 4), 'per_rank': {k: round(v, 4) for k, v in per.items()},
            'baseline_random': round(1.0 / 3.0, 4)}
