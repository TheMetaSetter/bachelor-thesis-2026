---
date: 2026-12-05
topic: Signed log1p normalization
status: proposed
---

# Plan: Signed `log1p` Normalization

## Goal

Update feature-level `log1p` scaling in `scripts/preprocess.py` and `raw_input` unscaling in `src/scoring.py` to use the general signed form $\operatorname{sign}(x)\,\ln(1 + |x|)$ and its inverse $\operatorname{sign}(z)\,(\exp(|z|) - 1)$. Keep existing non-negative behavior identical and keep `"robust"` / `"standard"` unchanged.

## Current evidence

1. `scripts/preprocess.py:466-473` (`_apply_log_transform`) currently rejects `values < 0` with `ValueError` and applies `np.log1p(values)`.
2. `src/scoring.py:10-18` (`_unscale_log1p`) currently applies `np.expm1(z)` / `z.expm1()` without preserving sign for negative $z$.
3. `tests/test_preprocess.py:43-50` (`test_scale_splits_log1p_rejects_negative_values`) expects `ValueError` on negative values.
4. `documents/logs/2026-12-05/plan/decisions-log-normalization.md:20-35` records the decision to use $\operatorname{sign}(x)\,\ln(1 + |x|)$ across all datasets.

## Phase 1: Update transform and inverse

### Stage 1: Switch preprocessing and scoring to signed `log1p`

1. [x] **Editor:** Update `_apply_log_transform` in `scripts/preprocess.py` to return `np.sign(values) * np.log1p(np.abs(values))` and remove the `values < 0` rejection.
2. [x] **Editor:** Update `_unscale_log1p` in `src/scoring.py` to compute `z = values * d + c` and return `np.sign(z) * np.expm1(np.abs(z))` for NumPy arrays and `z.sign() * z.abs().expm1()` for PyTorch tensors.

### Stage 2: Update unit tests

3. [x] **Editor:** Update `tests/test_preprocess.py` to replace the negative-value rejection test with a test verifying exact signed scaling for negative, zero, and positive inputs under `log1p_robust` and `log1p_standard`.
4. [x] **Editor:** Extend `tests/test_scoring.py::test_raw_input_scoring_inverts_log1p_for_numpy_and_torch` to include negative and zero raw values.

## Phase 2: Verify and review

### Stage 1: Run checks and inspect diff

5. [x] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_preprocess.py tests/test_scoring.py tests/test_data.py`.
6. [x] **Git:** Run `git diff --check` and inspect `git diff` for scope and 50-line function limits.
