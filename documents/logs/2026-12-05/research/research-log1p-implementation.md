---
date: 2026-12-05
topic: Feature-level log1p normalization verification
status: verified
---

# Research: Verification of Feature-Level `log1p` Normalization

## Summary

Implemented `log1p_robust` and `log1p_standard` in [scripts/preprocess.py](../../../../scripts/preprocess.py) and `log1p` inverse unscaling (`expm1`) for `raw_input` scoring in [src/scoring.py](../../../../src/scoring.py).

## Test results

- `.venv/bin/python -m pytest -q tests/test_preprocess.py tests/test_scoring.py tests/test_data.py tests/test_offline.py`: **37 passed** (with 3 pre-existing DataLoader worker-count warnings).
- `git diff --check`: exited with code `0`.

## Single-entity SMD check (`machine-1-6`, `scaler: log1p_robust`)

- Generated version directory: `8db08e6528a40970561d8d093a408f575be3a13f6fc4c1cc6ae1c7c4a06cd444` (from raw `machine-1-6` reconstructed from the baseline prepared split and cleaned up after verification).
- `scaler.json` recorded `"type": "log1p_robust"` and `"log_transform": "log1p"`.

### `test` split scaled quantile comparison (`machine-1-6`)

| Feature | Baseline `robust` `p95` | `log1p_robust` `p95` | Baseline `robust` `max` | `log1p_robust` `max` |
| --- | ---: | ---: | ---: | ---: |
| `feature_8` | 61.03 | 54.62 | 229.94 | 163.03 |
| `feature_9` | 103.25 | 103.09 | 33,333.13 | 23,105.05 |
| `feature_10` | 50.97 | 50.88 | 14,084.51 | 9,762.98 |

As expected for $[0, 1]$ raw inputs, `log1p_robust` compresses `1.0` spikes by ~31% (`1.0` to `0.693`), while `p95` values near `0` change only slightly because the `train` IQR remains small (`1e-5`–`1e-3`).
