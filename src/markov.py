"""Higher-order Markov chain on discrete regime labels, with backoff smoothing.

Ported verbatim from backtest_3.ipynb cell 8. Trains transition tables for every
order 1..order plus an unconditional marginal; at inference it backs off from the
longest matching history suffix to shorter orders when data is sparse. Laplace
smoothing prevents zero probabilities. Warmup labels (-1) are excluded from counts.
"""

import numpy as np


class HigherOrderMarkovChain:
    """
    Configurable-order Markov chain on discrete regime labels (0/1/2).
    Backoff: tries longest matching history suffix, falls back to shorter
    orders (down to unconditional marginal) when data is sparse.
    Laplace smoothing prevents zero probabilities.
    """

    def __init__(self, order=8, n_states=3, laplace=1.0, min_count=1):
        self.order = order; self.n_states = n_states
        self.laplace = laplace; self.min_count = min_count

    def fit(self, sequence):
        """
        Train on integer sequence. -1 values (warmup) are skipped:
        any n-gram containing -1 is excluded from counts.
        """
        seq = np.asarray(sequence, dtype=np.int8)
        n = len(seq)
        # Order 0: unconditional marginal
        valid = seq[seq >= 0].astype(int)
        cnt0 = np.bincount(valid, minlength=self.n_states).astype(float) + self.laplace
        self.marginal_ = cnt0 / cnt0.sum()
        # Orders 1..order
        self._raw_ = {}; self._prob_ = {}
        for k in range(1, self.order+1):
            raw_k = {}
            for t in range(k, n):
                hist = tuple(int(seq[t-k+j]) for j in range(k))
                nxt  = int(seq[t])
                if -1 in hist or nxt < 0: continue
                if hist not in raw_k: raw_k[hist] = np.zeros(self.n_states)
                raw_k[hist][nxt] += 1.0
            prob_k = {h: (c+self.laplace)/(c+self.laplace).sum() for h,c in raw_k.items()}
            self._raw_[k] = raw_k; self._prob_[k] = prob_k
        return self

    def predict_proba_order_used(self, history):
        """Return (proba_array, order_used). Backoff from longest to shortest."""
        h = tuple(int(x) for x in history[-self.order:])
        for k in range(min(len(h), self.order), 0, -1):
            sub = h[-k:]
            if -1 in sub: continue
            raw = self._raw_.get(k, {}).get(sub)
            if raw is not None and raw.sum() >= self.min_count:
                return self._prob_[k][sub], k
        return self.marginal_, 0

    def predict_proba(self, history):
        p, _ = self.predict_proba_order_used(history); return p
