---
date: 2026-12-05
topic: Feature-level log-normalization (log_e)
status: proposed
---

# Plan: Feature-Level Log-Normalization ($\log_e$)

## Goal

Add optional $\log_e$ (`np.log1p`) feature-level log-normalization to `scripts/preprocess.py` before affine scaling, and keep `raw_input` reconstruction scoring in `src/scoring.py` accurate when a log-normalized dataset is used. Keep existing `"robust"` and `"standard"` datasets, checksums, and runtime `WindowBatches` behavior unchanged.

## Current evidence

1. `scripts/preprocess.py:98` sets `"scaler": "robust"` as the default in `default_profile`. `scripts/preprocess.py:139-143` allows only `"robust"` or `"standard"`.
2. `scripts/preprocess.py:466-508` (`scale_splits`) fits `center` and `divisor` on `splits["train"]` only, applies `(values - center) / divisor` to `train`, `validation`, and `test`, and writes `scaler.json` with `"type": profile["scaler"]`.
3. `src/prepared_data.py:111-154` (`load_entity`) verifies `scaler.json` feature order and passes `scaler` to methods and scoring, without re-scaling `split["x"]`.
4. `src/scoring.py:29-40` (`reconstruction_scores`) computes `raw_input` residuals as `(reconstruction - x) * divisor`, assuming an affine scaler where `center` cancels.
5. `documents/logs/2026-12-05/plan/decisions-log-normalization.md` records the decision to use feature-level $\log_e$ (`np.log1p` / `np.expm1`) in `scripts/preprocess.py`.

## Design and boundary

Extend `profile["scaler"]` in `scripts/preprocess.py` with `"log1p_robust"` and `"log1p_standard"`. Keep `"robust"` as the unchanged default. When `"log1p_robust"` or `"log1p_standard"` is selected:
- Verify all feature values satisfy `values >= 0` before applying `np.log1p(values)` (fail loudly with `ValueError` if negative values occur).
- Apply `np.log1p` to `train`, `validation`, and `test` before fitting `center` and `divisor` on `train`.
- Record `"log_transform": "log1p"` in `scaler.json` alongside `"type"`, `"center"`, and `"divisor"`.

In `src/scoring.py::reconstruction_scores`, when `space == "raw_input"` and `settings["scaler"].get("log_transform") == "log1p"`, invert both `x` and `reconstruction` to original units with `expm1(values * divisor + center)` before subtracting. When `"log_transform"` is absent or `None`, keep the existing `(reconstruction - x) * divisor` path.

Outside scope: runtime re-scaling in `src/prepared_data.py`, `point_score_transform` changes in `src/config.py`, and running a full multi-entity benchmark.

## Phase 1: Establish baseline

### Stage 1: Inspect current scaling and tests

1. [x] **Git:** Confirm the active branch and record `git status --short`.
2. [x] **Code search:** Inspect `scripts/preprocess.py` (`load_profile`, `scale_splits`, `preprocess`), `src/scoring.py` (`reconstruction_scores`), and `tests/test_scoring.py`.
3. [x] **Code search:** Check `python_semantics.md` and `codebase-specific-preferences.md` (50-line function limit).
4. [x] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_scoring.py tests/test_data.py` and record baseline pass status.

## Phase 2: Implement feature-level `log1p` scaling and `raw_input` inverse

### Stage 1: Add `log1p_robust` and `log1p_standard` to `scripts/preprocess.py`

5. [x] **Editor:** Update `load_profile` in `scripts/preprocess.py` to accept `"log1p_robust"` and `"log1p_standard"` in addition to `"robust"` and `"standard"`.
6. [x] **Editor:** Extract a small helper `_apply_log_transform(values, scaler_name, entity, split_name)` in `scripts/preprocess.py` that validates `values >= 0` and returns `np.log1p(values)` when `scaler_name` starts with `"log1p_"`.
7. [x] **Editor:** Update `scale_splits` in `scripts/preprocess.py` to call `_apply_log_transform` on each split before fitting `center` and `divisor` on `splits["train"]`.
8. [x] **Editor:** Record `"log_transform": "log1p" if profile["scaler"].startswith("log1p_") else None` in the `scaler.json` dictionary returned by `scale_splits`.

### Stage 2: Support `log1p` inverse in `src/scoring.py`

9. [x] **Editor:** Add a small helper `_unscale_log1p(values, center, divisor)` in `src/scoring.py` supporting both NumPy arrays and PyTorch tensors via `np.expm1` / `torch.expm1`.
10. [x] **Editor:** Update `reconstruction_scores` in `src/scoring.py` so `space == "raw_input"` checks `settings["scaler"].get("log_transform") == "log1p"`, validates `center` and positive `divisor`, and computes `residual = _unscale_log1p(reconstruction, center, divisor) - _unscale_log1p(x, center, divisor)`.
11. [x] **Editor:** Preserve the existing `(reconstruction - x) * divisor` path when `log_transform` is absent or `None`.

### Stage 3: Add unit tests for preprocessing and scoring

12. [x] **Editor:** Add a pytest test (in `tests/test_preprocess.py` or `tests/test_data.py`) verifying `scale_splits` with `"log1p_robust"` and `"log1p_standard"`, checking `scaler.json` (`log_transform == "log1p"`), exact $\ln(1 + x)$ scaling values, and `ValueError` on negative inputs.
13. [x] **Editor:** Add a test in `tests/test_scoring.py` verifying `reconstruction_scores` in `"raw_input"` space with `"log_transform": "log1p"` for both NumPy arrays and PyTorch tensors (including 4D stochastic samples).

## Phase 3: Verify on one bounded SMD entity and review

### Stage 1: Run tests and single-entity preprocessing check

14. [x] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_scoring.py tests/test_data.py tests/test_offline.py`.
15. [x] **CLI:** Write a temporary profile YAML (`scaler: log1p_robust`, `entities: [machine-1-6]`) and run `scripts/preprocess.py --dataset smd --profile <temp_profile>` to verify a new `version_id` and `scaler.json` are created cleanly.
16. [x] **Python:** Inspect `machine-1-6/scaler.json` and `feature_8`, `feature_9`, `feature_10` scaled quantiles in the new `version_id` against the baseline `robust` version.

### Stage 2: Review and handoff

17. [x] **Git:** Run `git diff --check`.
18. [x] **Git:** Review `git diff` for scope, 50-line function limits, and unrelated changes; clean up any temporary profile or test output directories.
19. [x] **Markdown:** Record test results, new `version_id`, and `feature_8`/`feature_9`/`feature_10` quantile comparison in `documents/logs/2026-12-05/research/`.
