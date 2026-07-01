"""Matplotlib figures for the report. Ports the two key plotly charts from
backtest_3.ipynb cells 13-14 to static PNGs suitable for embedding in the paper.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless / file output
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REGIME_COLORS = {'bull': '#3fb950', 'bear': '#ff6b6b',
                 'noise': '#8b949e', 'ranging': '#58a6ff'}


def _regime_spans(states, index):
    out = []; i = 0
    while i < len(states):
        r = states[i]; j = i + 1
        while j < len(states) and states[j] == r:
            j += 1
        out.append((r, index[i], index[min(j, len(index)-1)])); i = j
    return out


def plot_equity_and_regime(df, equity_arr, trades_df, bnh_eq, dir_states,
                           cfg, out_path):
    """Price + regime shading + entries/exits, strategy vs buy-hold equity, drawdown."""
    idx = df.index
    eq_s = pd.Series(equity_arr, index=idx)
    peak = eq_s.cummax(); dd = (eq_s - peak) / peak * 100

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={'height_ratios': [0.5, 0.3, 0.2]})
    ax1, ax2, ax3 = axes

    # Panel 1: price + regime background + trade markers
    for reg, x0, x1 in _regime_spans(dir_states, idx):
        if reg in ('bull', 'bear'):
            ax1.axvspan(x0, x1, color=REGIME_COLORS[reg], alpha=0.10, lw=0)
    ax1.plot(idx, df['close'], color='#222', lw=0.6, label='ETH/USDT')
    if trades_df is not None and len(trades_df) > 0:
        for side, col, mk in [('long', '#1a7f37', '^'), ('short', '#c93c3c', 'v')]:
            m = trades_df['side'] == side
            if m.any():
                ax1.scatter([idx[r] for r in trades_df.loc[m, 'entry_bar']],
                            trades_df.loc[m, 'entry_price'], c=col, s=12,
                            marker=mk, label=f'{side} entry', zorder=3)
    ax1.set_ylabel('Price ($)'); ax1.set_title('ETH/USDT — Regime Shading & Trade Entries')
    ax1.legend(loc='upper left', fontsize=8, ncol=3)

    # Panel 2: equity vs buy-and-hold
    ax2.plot(idx, eq_s, color='#1f6feb', lw=1.3, label='Strategy')
    bnh = bnh_eq.dropna()
    ax2.plot(bnh.index, bnh.values, color='#bf8700', lw=1.0, ls='--',
             label='Buy & Hold ETH')
    ax2.axhline(cfg['init_capital'], color='#999', lw=0.7, ls=':')
    ax2.set_ylabel('Equity ($)'); ax2.legend(loc='upper left', fontsize=8)
    ax2.set_title('Equity Curve')

    # Panel 3: drawdown
    ax3.fill_between(idx, dd.values, 0, color='#c93c3c', alpha=0.4)
    ax3.set_ylabel('Drawdown (%)'); ax3.set_xlabel('Date')

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


# ── Phase 2 evaluation figures ───────────────────────────────────────────────
def plot_skill_comparison(skill_df, out_path):
    """Grouped bars of log-loss and Brier by predictor (lower = better).

    `skill_df` is indexed by predictor name with 'log_loss' and 'brier' columns
    (NaN log-loss, e.g. the hard-persistence one-hot, is skipped for that panel).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, title in [(axes[0], 'log_loss', 'Log-loss (cross-entropy)'),
                           (axes[1], 'brier', 'Brier score')]:
        sub = skill_df[col].dropna()
        if col == 'log_loss':
            # A hard one-hot ("persistence") is not a probabilistic forecast; its
            # log-loss is off-scale and would compress the informative bars.
            sub = sub[~sub.index.str.contains('persistence')]
        colors = ['#1f6feb' if n == 'order3 (model)' else '#8b949e' for n in sub.index]
        ax.bar(range(len(sub)), sub.values, color=colors)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.index, rotation=30, ha='right', fontsize=8)
        ax.set_title(title); ax.set_ylabel(col)
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(sub.values):
            ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    fig.suptitle('Directional forecast skill vs baselines (lower is better)')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_baseline_equity(df, equity_curves, random_band, cfg, out_path):
    """Equity curves for strategy vs trading baselines, with the random-null band.

    `equity_curves` maps label -> (equity Series). `random_band` is
    (median_series, lo_series, hi_series) or None.
    """
    idx = df.index
    fig, ax = plt.subplots(figsize=(13, 6))
    if random_band is not None:
        med, lo, hi = random_band
        ax.fill_between(idx, lo.values, hi.values, color='#8b949e', alpha=0.25,
                        label='Random null (5-95%)')
        ax.plot(idx, med.values, color='#8b949e', lw=0.8, ls=':', label='Random median')
    styles = {'Strategy (HMM+Markov)': ('#1f6feb', '-', 1.6),
              'Persistence-momentum': ('#a371f7', '-', 1.1),
              'MA crossover': ('#bf8700', '-', 1.1),
              'Buy & Hold ETH': ('#c93c3c', '--', 1.0)}
    for label, eq in equity_curves.items():
        col, ls, lw = styles.get(label, ('#333', '-', 1.0))
        e = eq.dropna()
        ax.plot(e.index, e.values, color=col, ls=ls, lw=lw, label=label)
    ax.axhline(cfg['init_capital'], color='#999', lw=0.7, ls=':')
    ax.set_ylabel('Equity ($)'); ax.set_xlabel('Date')
    ax.set_title('Strategy vs baselines (same folds, costs and execution)')
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_sharpe_bootstrap(sharpe_dist, point, ci_low, ci_high, out_path):
    """Histogram of bootstrap Sharpe estimates with point estimate and CI band."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sharpe_dist, bins=60, color='#1f6feb', alpha=0.7)
    ax.axvspan(ci_low, ci_high, color='#1f6feb', alpha=0.12, label='95% CI')
    ax.axvline(point, color='#0b3d91', lw=1.6, label=f'Point = {point:.2f}')
    ax.axvline(0, color='#c93c3c', lw=1.0, ls='--', label='Sharpe = 0')
    ax.set_xlabel('Annualized Sharpe (bootstrap resamples)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Stationary-bootstrap Sharpe: 95% CI [{ci_low:.2f}, {ci_high:.2f}]')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_oos_predictions(df, oos_p_bull, oos_p_bear, oos_vol_rank,
                         oos_markov_order, cfg, out_path):
    """Markov P(bull)/P(bear) with thresholds, vol rank, backoff order."""
    idx = df.index
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={'height_ratios': [0.4, 0.35, 0.25]})
    ax1, ax2, ax3 = axes

    ax1.plot(idx, oos_p_bull, color='#3fb950', lw=0.7, label='P(bull)')
    ax1.plot(idx, oos_p_bear, color='#ff6b6b', lw=0.7, label='P(bear)')
    ax1.axhline(cfg['long_threshold'], color='#3fb950', ls=':', lw=0.9,
                label=f"long={cfg['long_threshold']}")
    ax1.axhline(cfg['short_threshold'], color='#ff6b6b', ls=':', lw=0.9,
                label=f"short={cfg['short_threshold']}")
    ax1.set_ylabel('Probability'); ax1.legend(loc='upper left', fontsize=8, ncol=2)
    ax1.set_title('OOS Markov Direction Probabilities')

    for r, lbl, col in [(0, 'Low', '#58a6ff'), (1, 'Med', '#bf8700'), (2, 'High', '#ff6b6b')]:
        m = oos_vol_rank == r
        if m.any():
            ax2.scatter(idx[m], np.full(m.sum(), r), c=col, s=2, label=f'Vol {lbl}')
    ax2.set_ylabel('Vol rank'); ax2.set_yticks([0, 1, 2])
    ax2.legend(loc='upper left', fontsize=8, ncol=3); ax2.set_title('Vol HMM Regime')

    os2 = oos_markov_order.astype(float).copy(); os2[os2 < 0] = np.nan
    ax3.scatter(idx, os2, c='#a371f7', s=2)
    ax3.set_ylabel('Backoff order'); ax3.set_xlabel('Date')
    ax3.set_title('Markov Backoff Order Used')

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
