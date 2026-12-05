---
date: 2026-12-05
topic: Log-normalization in the codebase
status: complete
---

# Research: Ways of Using Log-Normalization in This Codebase

## Summary

No log-normalization (`log1p`, `np.log`, or `torch.log` on inputs or anomaly scores) exists in the codebase today. The project separates data preparation from runtime training and evaluation. Because of that boundary, log-normalization can be added at two main points:

1. **Feature-level preprocessing** in [scripts/preprocess.py](../../../../scripts/preprocess.py) before affine scaling.
2. **Score-level post-processing** in [src/scoring.py](../../../../src/scoring.py) and [src/config.py](../../../../src/config.py) via `point_score_transform`.

A third option is inside a specific model under `src/methods/`, though project rules restrict runtime data re-scaling.

---

## 1. Current State in Primary Sources

### Data preparation (`scripts/preprocess.py`)

- `default_profile` (`scripts/preprocess.py:62-109`) sets `"scaler": "robust"` as the default (line 98).
- `load_profile` (`scripts/preprocess.py:112-163`) allows a profile override for `scaler`, but accepts only `"robust"` or `"standard"` (lines 139-143).
- `scale_splits` (`scripts/preprocess.py:466-508`) fits parameters on `splits["train"]` only (line 482):
  - `"robust"` computes median and IQR (`Q_0.75 - Q_0.25`) with linear interpolation (lines 483-487).
  - `"standard"` computes mean and population standard deviation (`ddof=0`, lines 488-489).
  - Zero divisors become `1.0` (lines 490-491).
  - All splits (`train`, `validation`, `test`) use `(values - center) / divisor` (lines 494-497).
- `preprocess` (`scripts/preprocess.py:615-620`) hashes `profile`, `sources`, and `code_sha256` into `version_id`. Any change to `scripts/preprocess.py` or the profile creates a new prepared dataset version.

### Runtime data loading (`src/prepared_data.py` and `src/config.py`)

- `load_entity` (`src/prepared_data.py:111-154`) reads `scaler.json` and checks feature order (lines 130-134). It does not read `scaler["type"]` or re-scale values.
- `WindowBatches.__getitem__` (`src/prepared_data.py:233-249`) slices `self.split["x"][indices]` without transforms.
- `_validate_data` (`src/config.py:171-198`) enforces a closed schema (`_DATA_REQUIRED` and `_DATA_OPTIONAL`, lines 67-76). Runtime data profiles under `configs/data_profiles/` cannot set a `scaler` or `transform` key.
- `documents/specs/protocol-validation-rules.md` (line 33) requires runtime loading to reuse prepared values without splitting, filling, or scaling them again.

### Scoring and calibration (`src/scoring.py`, `src/offline.py`, `src/online.py`, `src/mustard_validation.py`)

- `reconstruction_scores` (`src/scoring.py:10-46`) supports `"raw_input"` space by multiplying residuals by `settings["scaler"]["divisor"]` (line 39). This assumes an affine scaler where `center` cancels in `reconstruction - x`.
- `_fit_transform` and `_transform` (`src/scoring.py:49-71`) support three `point_score_transform` options:
  - `"identity"`
  - `"validation_median_iqr"`
  - `"validation_mad_logistic"`
- `_validate_evaluation` (`src/config.py:215-292`) restricts `point_score_transform` to those three values (lines 223-229).
- Constraints on `point_score_transform`:
  - `score_space == "latent"` requires `point_score_transform == "identity"` (`src/config.py:230-237`).
  - `offline_monitor == "held_out_fpr"` requires `point_score_transform == "identity"` (`src/config.py:262-271`).
  - `_synthetic_thresholds` (`src/offline.py:147-184`) also requires `"identity"` (lines 151-154).
- All YAML files under `configs/evaluation_profiles/` currently set `point_score_transform: identity`.

### Methods and reference codebases

- `src/methods/` uses `torch.log`, `log_softmax`, and `logsumexp` only inside loss and sampling functions (`src/methods/mustard/retrieval.py:21`, `src/methods/mustard/contrastive.py:93-95`, `src/method_runtime.py:101`). No method applies log-normalization to input windows or scores.
- Existing method-internal normalizations are affine or L2 transforms:
  - Per-window z-score in `window_matrix` (`src/method_runtime.py:104-120`, used by `KMeansAD` and `IsolationForestAD`).
  - Validation median/IQR scaling in `stumpy_channel_ab.py` (lines 118-122).
  - Validation min-max scaling in `redlamp.py` (lines 126-152).
  - Causal EMA trend removal in `m2n2.py` (lines 69-85).
  - L2 normalization in `candi.py` (lines 169-173) and `mustard/retrieval.py` (lines 27, 37, 64, 82).
- `bsc-thesis-ref-codebases/Time-Series-Library/data_provider/data_loader.py` uses `StandardScaler`, `Normalizer`, and `instance_norm`. It does not use log-normalization.

---

## 2. Possible Ways to Add Log-Normalization

### Option A: Feature-level log-normalization in `scripts/preprocess.py`

This option matches the project's data-versioning contract in `documents/logs/2026-11-16/plan/decisions-tsad-preprocess.md` and `documents/specs/protocol-validation-rules.md`.

1. **Where to change:**
   - Allow a log transform option (for example, `"log1p_robust"` or `"log1p_standard"`, or a separate `log_transform` profile flag) in `default_profile` and `load_profile` (`scripts/preprocess.py:62-163`).
   - Apply `np.log1p` (for non-negative features such as SMD `[0, 1]` values) or `np.sign(x) * np.log1p(np.abs(x))` before fitting `center` and `divisor` in `scale_splits` (`scripts/preprocess.py:466-508`).
   - Record the transform name in `scaler.json` (`scripts/preprocess.py:498-508`).
2. **Effects and limits:**
   - Creates a new `version_id` under `data/preprocessed/<dataset>/<version_id>/`, so existing prepared data stays untouched.
   - Works with all models and both `offline` and `online` phases without changing `WindowBatches`.
   - **Important gap in `raw_input` scoring:** `reconstruction_scores` (`src/scoring.py:39`) computes `(reconstruction - x) * divisor`. On log-scaled data, that measures error in log space, not original raw input space, unless `reconstruction_scores` inverts the log transform with `expm1` after unscaling. For `score_space: latent` (used by MUSTARD), no inverse transform is needed.
   - **Non-negativity check:** `np.log1p(x)` requires `x > -1`. If negative values exist in other datasets, a guard or signed log (`sign(x) * log1p(|x|)`) is necessary.

### Option B: Score-level log transform in `src/scoring.py`

This option compresses heavy-tailed anomaly scores during calibration and evaluation, without changing prepared inputs.

1. **Where to change:**
   - Add a new transform name (for example, `"log1p"` or `"validation_log1p_iqr"`) to `_validate_evaluation` (`src/config.py:223-229`) and to `_fit_transform` / `_transform` (`src/scoring.py:49-71`).
2. **Effects and limits:**
   - Does not fix extreme input feature values (such as SMD `feature_9` reaching `33,333`) entering the neural network.
   - Blocked for MUSTARD `score_space: latent` and `offline_monitor: held_out_fpr` unless the `"identity"` requirement in `src/config.py:230-237, 262-271` and `src/offline.py:151-154` is relaxed.

### Option C: Model-level transform inside `src/methods/`

- A method could apply `torch.sign(x) * torch.log1p(torch.abs(x))` inside its own forward or batch-preparation step.
- This avoids regenerating Parquet files, but conflicts with `documents/logs/2026-11-16/detail/runtime-profile-contract.md` (line 177: *"No new training filter or input transformation is authorized here"*) and hides input scaling inside one method instead of `scaler.json`.
