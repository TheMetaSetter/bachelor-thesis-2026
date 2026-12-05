---
date: 2026-12-04
topic: Reuse DataLoader across MUSTARD epochs
status: verified
revision: 6885914f914672e094cc82378026fe71c2565f48
---

# Research report: Reuse DataLoader across MUSTARD epochs

## Summary

We moved repeated MUSTARD `DataLoader` creation outside the epoch loops in [src/methods/mustard/model.py](../../../../src/methods/mustard/model.py), [src/offline.py](../../../../src/offline.py), and [src/mustard_validation.py](../../../../src/mustard_validation.py). We also set `num_workers: 0` for readiness checks in [src/experiments.py](../../../../src/experiments.py).

All local unit tests passed after the final code edit. Remote Linux CUDA checks confirmed worker PID reuse across epochs, clean worker exit on normal completion, interrupt, and error, and exact test-score parity between `num_workers=0` and `num_workers=9`.

## Passed checks

### Local pytest suite (macOS, `.venv/bin/python`)

1. `tests/test_data.py`: **15 passed** in 6.66 s.
2. `tests/test_mustard.py`: **25 passed** in 10.22 s.
   - Includes `test_stage_b_initializes_from_reused_loader_after_early_stop` (step 20) and `test_fit_resume_matches_uninterrupted_with_reused_loaders` (step 21).
3. `tests/test_offline.py`: **12 passed** in 24.91 s.
   - Includes `test_reused_validation_loaders_match_one_shot_baseline` (step 28), checking calibration thresholds, clean scores, synthetic masks, metrics, and empty-window validation halves.
4. `tests/test_experiments.py`: **14 passed** in 15.17 s.
   - Includes `test_check_readiness_uses_zero_workers_and_rejects_empty_split` (step 30).

### Remote Linux CUDA checks (`e7dcb099a613`, NVIDIA GeForce RTX 5060 Ti, SMD `machine-1-6`)

1. **Worker PID reuse (batch-only, 4 batches per pass, `num_workers=9`):**
   - Pass 1 worker PIDs: `[3596, 3661, 3726, 3791, 3856, 3921, 3986, 4051, 4116]` (9 workers).
   - Pass 2 worker PIDs: `[3596, 3661, 3726, 3791, 3856, 3921, 3986, 4051, 4116]` (exact reuse).
   - Remaining worker PIDs after `loader = None`: **0**.
2. **Multi-loader lifecycle (2 epochs, `Mustard.fit` + `evaluate_epoch`, `O0`, CUDA, 9 workers per loader):**
   - Live loaders: 4 (`train`, `validation`, `calibration`, `held_out`).
   - Epoch 1 worker count: **36**. Epoch 2 worker count: **36**.
   - All 36 worker PIDs were reused from epoch 1 to epoch 2.
   - Peak simultaneous workers: **36**.
   - Peak total RSS (parent + forkserver + resource_tracker + 36 workers): **21,616,356 KiB** (~20.6 GiB).
   - Peak `/dev/shm` use: **4,480 bytes**.
   - Remaining workers and `/dev/shm` use after release:
     - Normal completion: **0** workers, **0 bytes**.
     - Early termination (`KeyboardInterrupt`): **0** workers, **0 bytes**.
     - Handled failure (`RuntimeError`): **0** workers, **0 bytes**.
3. **Bounded MUSTARD `O2` offline parity (`run_offline`, CUDA, 2 epochs per stage, `max_train_windows=1024`, `max_validation_windows=512`, `max_test_windows=512`):**
   - `test/point_scores.parquet` bytes (`num_workers=0` vs `num_workers=9`): **exact match**.
   - `stage_a` `best_held_out_fpr`: `0.0226890756302521` vs `0.0226890756302521` (exact match).
   - `stage_b` `best_held_out_fpr`: `0.10840336134453782` vs `0.10840336134453782` (exact match).

## Failures and test adjustments

- No required check failed after the final edits.
- During implementation, `test_selects_only_strictly_better_defined_fpr` in `tests/test_mustard.py` failed with `KeyError: 'identity'` because it passed `{}` splits to `Mustard.fit`. We stubbed `create_batch_loader` in that test as noted in the plan handoff.
- `test_monitored_checkpoint_resume_matches_uninterrupted_run` in `tests/test_offline.py` had a monkeypatched `_epoch` wrapper that did not accept `batch_loader`. We added `batch_loader=None` to that wrapper.
- Local `.venv` lacked `tqdm`, `vus`, and `affiliation`; we installed them with `uv pip install` before running `tests/test_offline.py`.

## Timings and resource assessment

### Batch-only comparison (SMD `machine-1-6`, `max_train_windows=1024`, 4 batches per pass)

| Configuration | Pass 1 (s) | Pass 2 (s) | Total (s) | Peak parent RSS (KiB) | Children RSS (KiB) | Peak `/dev/shm` (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `num_workers=0` (Step 7 baseline) | 0.011664 | 0.004733 | 0.016397 | 623,256 | 0 | 0 |
| `num_workers=9` (reusable `forkserver`) | 13.315296 | 0.014401 | 13.329697 | 653,448 | 4,950,512 | 1,120 |

### Bounded MUSTARD `O2` offline comparison (`run_offline`, CUDA, 2+2 epochs)

| Configuration | Stage A ep 1 (s) | Stage A ep 2 (s) | Stage B ep 1 (s) | Stage B ep 2 (s) | Total offline (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `num_workers=0` | 7.092 | 4.276 | 6.289 | 4.406 | 22.836 |
| `num_workers=9` (reusable) | 55.182 | 4.676 | 6.306 | 4.472 | 135.068 |

### Assessment

1. **Did reuse reduce total time?**
   - Reuse eliminated repeated worker-startup cost after epoch 1: Stage A epoch 2 dropped from `55.182 s` to `4.676 s`, and Stage B reused the already-started pools (`6.306 s` and `4.472 s`).
   - However, compared with `num_workers=0`, `num_workers=9` was **slower** in total wall time (`135.068 s` vs `22.836 s` offline; `13.330 s` vs `0.016 s` batch-only). `WindowBatches.__getitem__` slices in-memory NumPy arrays, so zero-worker batching is fast while `forkserver` startup of 9 workers per loader adds ~13 s per loader (~50 s for 4 loaders).
2. **Does measured resource use support nine workers per loader?**
   - On the tested 515 GiB RAM / 31 GiB `/dev/shm` container, 4 live loaders x 9 workers (36 workers) used **21.6 GiB RSS** and **4,480 bytes** `/dev/shm`, which fits on that host.
   - On smaller containers (16–24 GiB RAM), 21.6 GiB RSS across 36 workers leaves little headroom and provides no speed benefit over `num_workers=0` for in-memory slicing.

## Remaining limits

- End-to-end checks used bounded window limits (`max_train_windows=1024`, `max_validation_windows=512`, `max_test_windows=512`) and 2 epochs per stage. A full experiment was not run.
- Unrelated local change in `setup.sh` was preserved.
