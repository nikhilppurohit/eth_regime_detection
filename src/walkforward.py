"""Causal walk-forward engine. Corresponds to backtest_3.ipynb cell 9.

For each non-overlapping fold it re-fits both models from scratch:
  - HMM trains on feat_raw[ts:te]   and tests on feat_shifted[te:xe]
    (feat_shifted[t] = log(vol[t-1]) is causal at test time).
  - Markov trains on dir_state_int[ts:te] and predicts P(state_{t+1}) using the
    history dir_state_int[t-ORDER+1:t+1] (causal at close[t]).

Returns the out-of-sample (OOS) prediction arrays plus a per-fold diagnostics frame.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .hmm import GaussianHMM
from .markov import HigherOrderMarkovChain


@dataclass
class WalkForwardResult:
    oos_vol_rank: np.ndarray       # 0=Low 1=Med 2=High vol; -1 = no prediction
    oos_p_bull: np.ndarray
    oos_p_bear: np.ndarray
    oos_p_noise: np.ndarray
    oos_markov_order: np.ndarray   # backoff order actually used at each bar
    oos_vol_pred: np.ndarray       # predicted raw vol (state mean) for MAE metric
    fold_df: pd.DataFrame
    n_folds: int
    # ── Phase 2 (additive): baseline directional forecasts on the SAME bars ──
    # Emitted from the same per-fold fitted Markov chain so coverage is identical
    # to the deployed order-3 forecasts above. These do NOT affect any Phase 1
    # output; they exist only for the honest-skill comparison in src/skill.py.
    oos_p1_bull: np.ndarray = None    # order-1 (persistence-aware) forecast
    oos_p1_bear: np.ndarray = None
    oos_p1_noise: np.ndarray = None
    oos_p0_bull: np.ndarray = None    # order-0 marginal (training base rates)
    oos_p0_bear: np.ndarray = None
    oos_p0_noise: np.ndarray = None


def run_walkforward(features, df_index, cfg, verbose=True):
    feat_raw = features.feat_raw
    feat_shifted = features.feat_shifted
    vol_vals = features.vol_vals
    dir_state_int = features.dir_state_int
    adx_arr = features.adx_arr

    N = len(feat_raw)
    K = cfg['hmm_states']
    ORDER = cfg['markov_order']
    TRAIN = cfg['train_window']
    STEP = cfg['step_size']

    first_valid = max(int(np.argmax(~np.isnan(feat_raw))),
                      int(np.argmax(~np.isnan(adx_arr))))
    expected_folds = (N - first_valid - TRAIN) // STEP

    oos_vol_rank = np.full(N, -1, dtype=np.int8)
    oos_p_bull = np.full(N, np.nan, dtype=np.float64)
    oos_p_bear = np.full(N, np.nan, dtype=np.float64)
    oos_p_noise = np.full(N, np.nan, dtype=np.float64)
    oos_markov_order = np.full(N, -1, dtype=np.int8)
    oos_vol_pred = np.full(N, np.nan, dtype=np.float64)

    # Phase 2 baseline forecasts (order-1 and order-0 marginal), same coverage.
    oos_p1_bull = np.full(N, np.nan, dtype=np.float64)
    oos_p1_bear = np.full(N, np.nan, dtype=np.float64)
    oos_p1_noise = np.full(N, np.nan, dtype=np.float64)
    oos_p0_bull = np.full(N, np.nan, dtype=np.float64)
    oos_p0_bear = np.full(N, np.nan, dtype=np.float64)
    oos_p0_noise = np.full(N, np.nan, dtype=np.float64)

    fold_records = []
    ts = first_valid
    fold_ok = 0
    if verbose:
        print(f'Expected ~{expected_folds} folds. Running walk-forward...')

    for w in range(expected_folds + 10):
        te = ts + TRAIN
        xe = te + STEP
        if xe > N:
            break

        X_train_raw = feat_raw[ts:te]
        if np.isnan(X_train_raw).mean() > 0.05:
            ts += STEP
            continue

        fill = float(np.nanmean(X_train_raw))
        X_train = np.where(np.isnan(X_train_raw), fill, X_train_raw)
        X_test = np.where(np.isnan(feat_shifted[te:xe]), fill, feat_shifted[te:xe])

        # ── Fit HMM ───────────────────────────────────────────────────────
        try:
            hmm = GaussianHMM(n_states=K, max_iter=cfg['hmm_n_iter'],
                              tol=cfg['hmm_tol'], random_state=cfg['hmm_random_state'])
            hmm.fit(X_train[:, np.newaxis])
        except Exception:
            ts += STEP
            continue

        # Rank states: 0=Low, 1=Med, 2=High vol (ascending emission mean)
        order_idx = np.argsort(hmm.means_[:, 0])
        rank_map = np.empty(K, dtype=int)
        rank_map[order_idx] = np.arange(K)
        state_means_raw = (np.exp(hmm.means_[order_idx, 0]) if cfg['log_scale']
                           else hmm.means_[order_idx, 0].copy())

        ranked = rank_map[hmm.predict_causal(X_test[:, np.newaxis])]
        oos_vol_rank[te:xe] = ranked
        oos_vol_pred[te:xe] = state_means_raw[ranked]

        # ── Fit Markov ────────────────────────────────────────────────────
        seq_train = dir_state_int[ts:te]
        mkv = HigherOrderMarkovChain(order=ORDER, n_states=cfg['markov_n_states'],
                                     laplace=cfg['markov_laplace'],
                                     min_count=cfg['markov_min_count'])
        mkv.fit(seq_train)

        marginal = mkv.marginal_          # order-0 base rates for this fold
        prob1 = mkv._prob_.get(1, {})     # order-1 transition table (already fit)
        for t in range(te, xe):
            history = dir_state_int[t - ORDER + 1: t + 1]
            proba, ord_used = mkv.predict_proba_order_used(tuple(history))
            oos_p_bull[t] = proba[0]
            oos_p_bear[t] = proba[1]
            oos_p_noise[t] = proba[2]
            oos_markov_order[t] = ord_used

            # Baselines from the same fitted chain (Phase 2, additive):
            #   order-0 = unconditional marginal; order-1 = conditioned on the
            #   single current state (backing off to marginal when unseen/warmup).
            oos_p0_bull[t] = marginal[0]
            oos_p0_bear[t] = marginal[1]
            oos_p0_noise[t] = marginal[2]
            cur = int(dir_state_int[t])
            p1 = prob1.get((cur,), marginal) if cur >= 0 else marginal
            oos_p1_bull[t] = p1[0]
            oos_p1_bear[t] = p1[1]
            oos_p1_noise[t] = p1[2]

        # ── Diagnostics ───────────────────────────────────────────────────
        ae = np.abs(oos_vol_pred[te:xe] - vol_vals[te:xe])
        ae = ae[~np.isnan(ae)]
        try:
            test_ll = hmm.score(X_test[:, np.newaxis])
        except Exception:
            test_ll = np.nan
        fold_records.append({
            'fold': w, 'test_start': df_index[te], 'test_end': df_index[xe-1],
            'train_ll': float(hmm.log_likelihood_), 'test_ll': test_ll,
            'vol_mae': float(ae.mean()) if len(ae) > 0 else np.nan,
            'vol_rmse': float(np.sqrt((ae**2).mean())) if len(ae) > 0 else np.nan,
            'mean_low_vol': float(state_means_raw[0]),
            'mean_med_vol': float(state_means_raw[1]),
            'mean_high_vol': float(state_means_raw[2]),
            'markov_orders': np.bincount(
                oos_markov_order[te:xe][oos_markov_order[te:xe] >= 0].astype(int),
                minlength=ORDER+1).tolist(),
        })
        ts += STEP
        fold_ok += 1
        if verbose and fold_ok % 20 == 0:
            print(f'  Fold {fold_ok}/{expected_folds}...', end='\r')

    fold_df = pd.DataFrame(fold_records)
    oos_mask = oos_vol_rank >= 0
    if verbose:
        print(f'\nDone: {fold_ok} folds | OOS: {oos_mask.sum():,}/{N:,} bars '
              f'({oos_mask.sum()/N*100:.1f}%)')
        for r, lbl in [(0, 'Low'), (1, 'Med'), (2, 'High')]:
            cnt = (oos_vol_rank[oos_mask] == r).sum()
            print(f'  Vol Rank {r} ({lbl}): {cnt:,} ({cnt/oos_mask.sum()*100:.1f}%)')
        print('Markov backoff order distribution:')
        all_ord = oos_markov_order[oos_markov_order >= 0]
        if len(all_ord) > 0:
            for o, cnt in pd.Series(all_ord).value_counts().sort_index().items():
                print(f'  Order {o}: {cnt:,} ({cnt/len(all_ord)*100:.1f}%)')

    return WalkForwardResult(
        oos_vol_rank=oos_vol_rank, oos_p_bull=oos_p_bull, oos_p_bear=oos_p_bear,
        oos_p_noise=oos_p_noise, oos_markov_order=oos_markov_order,
        oos_vol_pred=oos_vol_pred, fold_df=fold_df, n_folds=fold_ok,
        oos_p1_bull=oos_p1_bull, oos_p1_bear=oos_p1_bear, oos_p1_noise=oos_p1_noise,
        oos_p0_bull=oos_p0_bull, oos_p0_bear=oos_p0_bear, oos_p0_noise=oos_p0_noise,
    )
