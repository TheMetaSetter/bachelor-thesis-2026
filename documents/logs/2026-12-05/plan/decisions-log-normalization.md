---
date: 2026-12-05
topic: Feature-level log-normalization decisions
status: decided
---

# Decisions: Feature-Level Log-Normalization ($\log_e$)

## 1. Boundary and Ownership

- **Decision:** Apply log-normalization in data preparation ([scripts/preprocess.py](../../../../scripts/preprocess.py), Option A) before fitting `center` and `divisor` in `scale_splits`.
- **Rationale:** Matches the project contract in [protocol-validation-rules.md](../../../specs/protocol-validation-rules.md) (line 33), where `scripts/preprocess.py` owns scaling and runtime loading ([src/prepared_data.py](../../../../src/prepared_data.py)) reuses prepared values without re-scaling.
- **Versioning:** Store the transform metadata in `scaler.json` and generate a new `version_id` under `data/preprocessed/<dataset>/<version_id>/`. Existing prepared datasets stay unchanged.

## 2. Logarithm Base

- **Decision:** Use the natural logarithm ($\log_e$) via `np.log1p` (and `np.expm1` when inverting).
- **Rationale:** Under affine scaling $\tilde{x}_{t,j} = (u_{t,j} - c_j) / d_j$, any constant change-of-base factor $1 / \ln(b)$ cancels out between $u_{t,j}$, $c_j$, and $d_j$. Base $e$ provides built-in `log1p`/`expm1` precision near $0$ without extra constants.

## 3. Signed Log Transform and Scaling Equations

- **Decision:** Always use the general signed form $\operatorname{sign}(x)\,\ln(1 + |x|)$ in `scripts/preprocess.py` instead of rejecting negative values.
- **Rationale:** Datasets such as IOPS, SWaT, and NASA can contain negative values. The signed form stays strictly monotonic, preserves $0 \mapsto 0$, equals $\ln(1 + x)$ for all $x \ge 0$, and inverts cleanly for `raw_input` scoring.

1. **Element-wise signed log transform** (applied to `train`, `validation`, and `test` after missing-value handling):
   $$u_{t,j} = \operatorname{sign}(x_{t,j})\,\ln(1 + |x_{t,j}|)$$
2. **Fit parameters on `train` only** ($U^{\text{train}}_{:,j}$, $N_{\text{train}}$ rows):
   - **Robust:** $c_j = Q_{0.50}(U^{\text{train}}_{:,j})$, $r_j = Q_{0.75}(U^{\text{train}}_{:,j}) - Q_{0.25}(U^{\text{train}}_{:,j})$ (linear interpolation).
   - **Standard:** $c_j = \frac{1}{N_{\text{train}}}\sum_{t=1}^{N_{\text{train}}} u_{t,j}^{\text{train}}$, $r_j = \sqrt{\frac{1}{N_{\text{train}}}\sum_{t=1}^{N_{\text{train}}} (u_{t,j}^{\text{train}} - c_j)^2}$ (`ddof=0`).
3. **Zero-divisor guard and affine scaling** (all splits):
   $$d_j = \begin{cases} 1, & \text{if } r_j = 0 \\ r_j, & \text{otherwise} \end{cases}, \qquad \tilde{x}_{t,j} = \frac{u_{t,j} - c_j}{d_j}$$
4. **Inverse transform for `raw_input` scoring** (with $z_{t,j} = d_j \tilde{x}_{t,j} + c_j$):
   $$x_{t,j} = \operatorname{sign}(z_{t,j})\,\bigl(\exp(|z_{t,j}|) - 1\bigr)$$

## 4. Open Items and Constraints

- **`raw_input` scoring ([src/scoring.py](../../../../src/scoring.py#L29-L40)):** `reconstruction_scores` currently multiplies residuals by `divisor` only. On log-normalized data, that computes MSE in log space unless `reconstruction_scores` inverts the log transform with `expm1(d_j * x + c_j)`. (`score_space: latent` does not need this inverse.)
- **SMD dynamic range:** Raw SMD values lie in $[0, 1]$, so `log1p` compresses `1.0` spikes to `0.693` while leaving tiny `1e-5` IQRs nearly unchanged unless paired with `standard` scaling or a pre-scale factor.
