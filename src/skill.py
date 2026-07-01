"""Honest predictive-skill metrics for the directional forecasts (Phase 2).

The Phase 1 report advertised a `markov_accuracy ≈ 0.92`. That number is a
persistence illusion: the hysteresis direction labels are extremely sticky, so a
trivial "next = current" rule scores almost identically. Raw accuracy therefore
measures autocorrelation, not forecasting skill.

This module scores the *probabilistic* forecasts properly and relative to
baselines, using three-class targets (0=bull, 1=bear, 2=noise):

  * multiclass log-loss (cross-entropy)   — proper score, punishes overconfidence
  * multiclass Brier score                — proper score, bounded [0, 2]
  * plain accuracy                        — kept only to expose the illusion
  * balanced accuracy (mean recall)       — robust to the noise-class majority
  * confusion matrix
  * skill score vs a reference forecast   — 1 − loss_model / loss_reference

All functions are pure (no I/O) and operate on a stacked probability matrix
`proba` of shape (N, 3) whose columns are P(bull), P(bear), P(noise), the integer
truth vector `y` (values in {0,1,2} or -1 for warmup), and a boolean `mask`
selecting the bars to score.
"""

import numpy as np

N_CLASSES = 3
CLASS_NAMES = ('bull', 'bear', 'noise')
_EPS = 1e-15


def stack_proba(p_bull, p_bear, p_noise):
    """Stack three per-bar probability arrays into an (N, 3) matrix."""
    return np.column_stack([p_bull, p_bear, p_noise]).astype(np.float64)


def next_state_target(dir_state_int):
    """Actual next directional state: y[t] = dir_state_int[t+1].

    The forecast at bar t predicts the state at t+1, so the target is the label
    shifted back by one. The final bar has no successor (handled by the mask).
    """
    return np.roll(dir_state_int, -1)


def valid_mask(proba, y):
    """Bars that can be scored: a real forecast exists and the target is known.

    Mirrors the `markov_valid` construction in metrics.py: exclude warmup targets
    (y < 0), bars with no forecast (NaN probabilities), and the wrapped last bar.
    """
    m = (~np.isnan(proba).any(axis=1)) & (y >= 0)
    m[-1] = False   # np.roll wraps the last element; it has no true successor
    return m


def _apply(proba, y, mask):
    return proba[mask], y[mask].astype(int)


def multiclass_log_loss(proba, y, mask):
    """Mean negative log-likelihood of the true class. Lower is better."""
    p, yt = _apply(proba, y, mask)
    if len(yt) == 0:
        return np.nan
    picked = np.clip(p[np.arange(len(yt)), yt], _EPS, 1.0)
    return float(-np.mean(np.log(picked)))


def multiclass_brier(proba, y, mask):
    """Mean squared error between the forecast and the one-hot truth. [0, 2]."""
    p, yt = _apply(proba, y, mask)
    if len(yt) == 0:
        return np.nan
    onehot = np.zeros_like(p)
    onehot[np.arange(len(yt)), yt] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def accuracy(proba, y, mask):
    """Plain top-1 accuracy (argmax). Retained to expose the persistence illusion."""
    p, yt = _apply(proba, y, mask)
    if len(yt) == 0:
        return np.nan
    return float(np.mean(np.argmax(p, axis=1) == yt))


def confusion_matrix(proba, y, mask):
    """3x3 counts, rows = true class, cols = predicted (argmax) class."""
    p, yt = _apply(proba, y, mask)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    if len(yt) == 0:
        return cm
    pred = np.argmax(p, axis=1)
    for t, q in zip(yt, pred):
        cm[t, q] += 1
    return cm


def balanced_accuracy(proba, y, mask):
    """Mean per-class recall — unaffected by the dominant noise class."""
    cm = confusion_matrix(proba, y, mask)
    recalls = []
    for k in range(N_CLASSES):
        denom = cm[k].sum()
        if denom > 0:
            recalls.append(cm[k, k] / denom)
    return float(np.mean(recalls)) if recalls else np.nan


def skill_score(loss_model, loss_reference):
    """Fraction of the reference loss removed by the model.

    > 0 means the model beats the reference; 0 means no improvement; < 0 means it
    is worse. Undefined if the reference loss is (near) zero.
    """
    if loss_reference is None or not np.isfinite(loss_reference) or loss_reference <= _EPS:
        return np.nan
    return float(1.0 - loss_model / loss_reference)


def score_all(proba, y, mask):
    """Convenience: every scalar metric for one forecast, as a dict."""
    return {
        'log_loss': multiclass_log_loss(proba, y, mask),
        'brier': multiclass_brier(proba, y, mask),
        'accuracy': accuracy(proba, y, mask),
        'balanced_accuracy': balanced_accuracy(proba, y, mask),
        'n_scored': int(mask.sum()),
    }
