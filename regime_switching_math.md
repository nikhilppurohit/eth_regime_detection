# Mathematics of the Higher-Order Markov Chain Regime Model

*As implemented in `backtest_3.ipynb` — ETH Markov-HMM Regime Trading Strategy v3*

---

## 1. Input Indicators

The Markov chain operates on a discrete label sequence derived from two technical indicators: the **Average Directional Index (ADX)** and the **Choppiness Index**. Both use a 14-bar period on 4-hour OHLC data.

### 1.1 True Range

The foundation for both indicators is the True Range at bar $t$:

$$\text{TR}_t = \max\!\bigl(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|\bigr)$$

where $H_t$, $L_t$, $C_t$ are the high, low, and close prices.

### 1.2 Average Directional Index (ADX)

**Directional movement:**

$$\text{DM}^+_t = \begin{cases} H_t - H_{t-1} & \text{if } (H_t - H_{t-1}) > (L_{t-1} - L_t) \text{ and } > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{DM}^-_t = \begin{cases} L_{t-1} - L_t & \text{if } (L_{t-1} - L_t) > (H_t - H_{t-1}) \text{ and } > 0 \\ 0 & \text{otherwise} \end{cases}$$

**Wilder smoothing** with period $n = 14$. The first smoothed value is a simple mean; subsequent values use an exponential decay:

$$\widetilde{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i, \qquad \widetilde{X}_t = \widetilde{X}_{t-1} \cdot \frac{n-1}{n} + X_t \cdot \frac{1}{n}, \quad t > n$$

Applied to $\text{TR}$, $\text{DM}^+$, and $\text{DM}^-$ separately to get $\widetilde{\text{TR}}_t$, $\widetilde{\text{DM}}^+_t$, $\widetilde{\text{DM}}^-_t$.

**Directional indicators:**

$$\text{DI}^+_t = 100 \cdot \frac{\widetilde{\text{DM}}^+_t}{\widetilde{\text{TR}}_t}, \qquad \text{DI}^-_t = 100 \cdot \frac{\widetilde{\text{DM}}^-_t}{\widetilde{\text{TR}}_t}$$

**DX and ADX:**

$$\text{DX}_t = 100 \cdot \frac{|\text{DI}^+_t - \text{DI}^-_t|}{\text{DI}^+_t + \text{DI}^-_t}$$

$$\text{ADX}_t = \widetilde{\text{DX}}_t \quad \text{(Wilder-smoothed DX with period } n = 14\text{)}$$

ADX measures **trend strength** independent of direction. Values above ~25 indicate trending conditions; the direction is determined separately by comparing $\text{DI}^+$ vs $\text{DI}^-$.

### 1.3 Choppiness Index

$$\text{CHOP}_t = \frac{100 \cdot \log_{10}\!\left(\dfrac{\sum_{i=t-n+1}^{t} \text{TR}_i}{H_{t-n+1:t} - L_{t-n+1:t}}\right)}{\log_{10}(n)}, \qquad n = 14$$

where $H_{t-n+1:t}$ and $L_{t-n+1:t}$ are the rolling $n$-bar high and low.

CHOP ranges from 0 to 100. High values (~61.8–100) indicate choppy/ranging markets; low values (~0–38.2) indicate strong trending conditions. The theoretical bounds come from the fractal dimension interpretation of the formula.

---

## 2. Composite Score and Label Generation

### 2.1 Normalisation

Both indicators are normalised to $[0, 1]$ and oriented so that **higher = more trending**:

$$\text{ADX}_{\text{norm},t} = \text{clip}\!\left(\frac{\text{ADX}_t}{50},\, 0,\, 1\right)$$

$$\text{CHOP}_{\text{norm},t} = \text{clip}\!\left(\frac{100 - \text{CHOP}_t}{61.8},\, 0,\, 1\right)$$

The divisor 61.8 aligns with the Choppiness Index's Fibonacci-derived threshold for trend/chop separation.

### 2.2 Composite Score

The two normalised signals are combined with equal weight:

$$c_t = 0.5 \cdot \text{ADX}_{\text{norm},t} + 0.5 \cdot \text{CHOP}_{\text{norm},t}$$

### 2.3 State Machine with Hysteresis

A causal forward-pass state machine converts $c_t$ and the sign of $(\text{DI}^+_t - \text{DI}^-_t)$ into a discrete label. Hysteresis prevents rapid flickering between states by requiring the signal to cross **different thresholds** to enter vs exit a state:

| Current State | Condition | Next State |
|--------------|-----------|------------|
| Bull / Bear | $c_t < 0.42$ | Noise |
| Bull / Bear | $c_t \geq 0.42$ | Bull if $\text{DI}^+ > \text{DI}^-$, else Bear |
| Ranging | $c_t > 0.50$ | Noise |
| Ranging | $c_t \leq 0.50$ | Ranging (stay) |
| Noise | $c_t > 0.60$ | Bull if $\text{DI}^+ > \text{DI}^-$, else Bear |
| Noise | $c_t < 0.35$ | Ranging |
| Noise | otherwise | Noise (stay) |

The hysteresis bands are:
- **Trend entry** at $c_t > 0.60$, **trend exit** at $c_t < 0.42$ (gap of 0.18)
- **Range entry** at $c_t < 0.35$, **range exit** at $c_t > 0.50$ (gap of 0.15)

### 2.4 Integer Label Mapping

The four states are collapsed to three integer labels for the Markov chain:

$$d_t = \begin{cases} 0 & \text{Bull} \\ 1 & \text{Bear} \\ 2 & \text{Noise or Ranging} \\ -1 & \text{Warmup (ADX or CHOP is NaN)} \end{cases}$$

The label $-1$ acts as a sentinel: any n-gram containing $-1$ is excluded from Markov training counts.

---

## 3. Higher-Order Markov Chain

### 3.1 Definition

An order-$m$ Markov chain assumes the next state depends only on the last $m$ states:

$$P(d_{t+1} \mid d_t, d_{t-1}, \ldots, d_1) = P(d_{t+1} \mid d_{t-m+1}, \ldots, d_t)$$

The implementation uses $m = 3$ (3rd-order) over $K = 3$ states $\{0, 1, 2\}$, giving $K^m = 27$ possible history tuples.

### 3.2 Training: Transition Counts

For each order $k \in \{1, \ldots, m\}$, raw transition counts are accumulated over the training sequence of length $T$:

$$\text{raw}_k[h][j] = \sum_{t=k}^{T} \mathbf{1}\!\bigl[d_{t-k+1:t} = h\bigr] \cdot \mathbf{1}\!\bigl[d_t = j\bigr]$$

where $h = (d_{t-k+1}, \ldots, d_{t-1})$ is the history tuple of length $k$ and $j$ is the next state. Any n-gram containing $-1$ is skipped.

The order-0 unconditional marginal is computed from all valid labels:

$$\text{raw}_0[j] = \#\{t : d_t = j,\; d_t \neq -1\}$$

### 3.3 Laplace Smoothing

To prevent zero probabilities on unseen history tuples, a Laplace (additive) smoothing constant $\alpha = 1.0$ is added to every count before normalising. This is equivalent to placing a symmetric Dirichlet prior $\text{Dir}(\alpha, \ldots, \alpha)$ on each transition row:

$$\hat{P}(d_{t+1} = j \mid h) = \frac{\text{raw}_k[h][j] + \alpha}{\displaystyle\sum_{j'=0}^{K-1} \bigl(\text{raw}_k[h][j'] + \alpha\bigr)}$$

For the order-0 marginal:

$$\hat{P}^{(0)}(j) = \frac{\text{raw}_0[j] + \alpha}{\displaystyle\sum_{j'=0}^{K-1} \bigl(\text{raw}_0[j'] + \alpha\bigr)}$$

### 3.4 Backoff Prediction

At inference bar $t$, the history is $h = (d_{t-m+1}, \ldots, d_t)$. The model tries the longest matching history first and backs off to shorter orders when the history was not seen in training or has insufficient counts ($\tau = 1$):

$$\hat{\mathbf{p}}_t = \begin{cases} \hat{P}^{(m)}(\cdot \mid h_{-m:}) & \text{if } \sum_j \text{raw}_m[h_{-m:}][j] \geq \tau \\ \hat{P}^{(m-1)}(\cdot \mid h_{-(m-1):}) & \text{else if seen at order } m-1 \\ \quad\vdots \\ \hat{P}^{(1)}(\cdot \mid h_{-1:}) & \text{else if seen at order } 1 \\ \hat{P}^{(0)}(\cdot) & \text{otherwise (pure marginal)} \end{cases}$$

where $h_{-k:}$ denotes the last $k$ elements of $h$.

With $m = 3$ and $K = 3$ there are only 27 history tuples, so all are typically seen within a 2000-bar training window and backoff to order 0 is rare. The order actually used at each bar is logged in `oos_markov_order[t]` for diagnostics.

### 3.5 Output

At each bar $t$ (computed at market close, executed at next open), the model emits a probability vector over next-bar direction:

$$\hat{\mathbf{p}}_t = \bigl(\hat{P}_t^{\text{bull}},\; \hat{P}_t^{\text{bear}},\; \hat{P}_t^{\text{noise}}\bigr), \qquad \sum_{j=0}^{2} \hat{p}_t^j = 1$$

---

## 4. Walk-Forward Validation

### 4.1 Protocol

The dataset is partitioned into non-overlapping train/test folds:

$$[\underbrace{t_s,\; t_e}_{\text{train }\;(T_w = 2000\text{ bars})}] \;\Big|\; [\underbrace{t_e,\; t_e + S}_{\text{test }\;(S = 168\text{ bars})}]$$

The Markov chain is re-fitted from scratch on every fold using only `dir_state_int[ts:te]`.

### 4.2 Causal Guarantee

At bar $t$ in the test window, only past labels enter the prediction:

$$\text{history} = \bigl(d_{t-m+1},\, d_{t-m+2},\, \ldots,\, d_t\bigr)$$

The signal $\hat{\mathbf{p}}_t$ is formed at $\text{close}[t]$ and the resulting trade is entered at $\text{open}[t+1]$. No future information is used.

---

## 5. Signal Generation and Position Sizing

### 5.1 Entry Conditions

A signal is generated only when the volatility regime (from HMM) is Low or Medium ($v_t \in \{0, 1\}$):

$$\text{signal}_t = \begin{cases} \text{Long} & \hat{P}_t^{\text{bull}} > \theta_L = 0.65 \\ \text{Short} & \hat{P}_t^{\text{bear}} > \theta_S = 0.60 \\ \text{Flat} & \text{otherwise or } v_t = 2 \end{cases}$$

### 5.2 Probability-Scaled Position Size

$$\text{size}_t = Q_{\text{base}} \times \hat{p}_t \times m_v$$

where $\hat{p}_t$ is $\hat{P}_t^{\text{bull}}$ (long) or $\hat{P}_t^{\text{bear}}$ (short), $Q_{\text{base}} = 1.0$ ETH, and:

$$m_v = \begin{cases} 1.5 & v_t = 0 \;\text{(Low vol)} \\ 1.0 & v_t = 1 \;\text{(Med vol)} \end{cases}$$

Higher Markov conviction directly scales position size; low-volatility conditions allow a 50% size increase.

---

## Summary

| Stage | Input | Output |
|-------|-------|--------|
| Indicators | OHLC prices | $\text{ADX}_t$, $\text{CHOP}_t$, $\text{DI}^+_t$, $\text{DI}^-_t$ |
| Composite score | ADX, CHOP | $c_t \in [0, 1]$ |
| State machine | $c_t$, $\text{DI}^+_t - \text{DI}^-_t$ | $d_t \in \{0, 1, 2, -1\}$ |
| Markov training | $d_{t_s:t_e}$ | Transition tables $\hat{P}^{(k)}$ for $k = 0, \ldots, 3$ |
| Markov inference | $d_{t-2}, d_{t-1}, d_t$ | $\hat{\mathbf{p}}_t = (\hat{P}^{\text{bull}}, \hat{P}^{\text{bear}}, \hat{P}^{\text{noise}})$ |
| Signal | $\hat{\mathbf{p}}_t$, $v_t$ | Long / Short / Flat + position size |
