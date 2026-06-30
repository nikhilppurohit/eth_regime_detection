"""From-scratch 3-state Gaussian HMM trained by EM (Baum-Welch).

Ported verbatim from backtest_3.ipynb cell 7. Deliberately hand-coded (no
hmmlearn) to demonstrate the forward-backward / EM mechanics. `predict_causal`
uses a forward pass only — no backward smoothing — so it is lookahead-free at
test time.
"""

import numpy as np
from scipy import stats
from scipy.special import logsumexp


class GaussianHMM:
    """3-state Gaussian HMM (EM). predict_causal() uses forward pass only."""

    def __init__(self, n_states=3, max_iter=100, tol=1e-5, random_state=42):
        self.n_states = n_states; self.max_iter = max_iter
        self.tol = tol; self.random_state = random_state

    def _init_params(self, X):
        K, D = self.n_states, X.shape[1]
        A = np.full((K,K), 0.05/max(K-1,1)); np.fill_diagonal(A, 0.95)
        A /= A.sum(1, keepdims=True)
        pi = np.ones(K)/K
        mu = np.column_stack([np.percentile(X[:,d], np.linspace(5,95,K)) for d in range(D)])
        sigma = np.column_stack([np.full(K, np.std(X[:,d])*0.5) for d in range(D)])
        return pi, A, mu, sigma

    def _log_emission(self, X, mu, sigma):
        T, D = X.shape; K = mu.shape[0]
        lp = np.zeros((T, K))
        for k in range(K):
            for d in range(D):
                lp[:,k] += stats.norm.logpdf(X[:,d], loc=float(mu[k,d]),
                                              scale=max(float(sigma[k,d]), 1e-8))
        return lp

    def _forward_backward(self, log_p, pi, A):
        n, K = log_p.shape
        logA = np.log(np.clip(A, 1e-300, 1.0))
        la = np.empty((n, K))
        la[0] = np.log(np.clip(pi, 1e-300, 1.0)) + log_p[0]
        for t in range(1, n):
            la[t] = logsumexp(la[t-1,:,None] + logA, axis=0) + log_p[t]
        ll = float(logsumexp(la[-1]))
        lb = np.zeros((n, K))
        for t in range(n-2, -1, -1):
            lb[t] = logsumexp(logA + log_p[t+1] + lb[t+1], axis=1)
        lg = la + lb; lg -= logsumexp(lg, axis=1, keepdims=True)
        gamma = np.exp(lg)
        lxi = la[:-1,:,None] + logA[None] + log_p[1:,None,:] + lb[1:,None,:]
        lxi -= logsumexp(lxi.reshape(n-1,-1), axis=1)[:,None,None]
        xi = np.exp(lxi)
        return gamma, xi, ll

    def _m_step(self, X, gamma, xi):
        K, D = self.n_states, X.shape[1]
        pi = gamma[0] / (gamma[0].sum() + 1e-300)
        A = xi.sum(0); A /= A.sum(1, keepdims=True)
        mu = np.zeros((K, D)); sigma = np.zeros((K, D))
        for k in range(K):
            gk = gamma[:,k]; Nk = gk.sum() + 1e-300
            mu[k] = (gk[:,None]*X).sum(0)/Nk
            diff = X - mu[k]
            sigma[k] = np.maximum(np.sqrt(np.maximum((gk[:,None]*diff**2).sum(0)/Nk, 0.0)), 1e-8)
        return pi, A, mu, sigma

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1: X = X[:,np.newaxis]
        pi, A, mu, sigma = self._init_params(X)
        prev_ll = -np.inf
        for _ in range(self.max_iter):
            log_p = self._log_emission(X, mu, sigma)
            gamma, xi, ll = self._forward_backward(log_p, pi, A)
            pi, A, mu, sigma = self._m_step(X, gamma, xi)
            if abs(ll - prev_ll) < self.tol: break
            prev_ll = ll
        self.pi_ = pi; self.transmat_ = A
        self.means_ = mu; self.scales_ = sigma
        self.log_likelihood_ = ll
        return self

    def predict_causal(self, X):
        """Forward pass only — no backward smoothing, no lookahead."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1: X = X[:,np.newaxis]
        log_p = self._log_emission(X, self.means_, self.scales_)
        n, K = log_p.shape
        logA = np.log(np.clip(self.transmat_, 1e-300, 1.0))
        la = np.empty((n, K))
        la[0] = np.log(np.clip(self.pi_, 1e-300, 1.0)) + log_p[0]
        for t in range(1, n):
            la[t] = logsumexp(la[t-1,:,None] + logA, axis=0) + log_p[t]
        la -= logsumexp(la, axis=1, keepdims=True)
        return np.argmax(la, axis=1)

    def score(self, X):
        """Total log-likelihood (for fold diagnostics)."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1: X = X[:,np.newaxis]
        log_p = self._log_emission(X, self.means_, self.scales_)
        n, K = log_p.shape
        logA = np.log(np.clip(self.transmat_, 1e-300, 1.0))
        la = np.empty((n, K))
        la[0] = np.log(np.clip(self.pi_, 1e-300, 1.0)) + log_p[0]
        for t in range(1, n):
            la[t] = logsumexp(la[t-1,:,None] + logA, axis=0) + log_p[t]
        return float(logsumexp(la[-1]))
