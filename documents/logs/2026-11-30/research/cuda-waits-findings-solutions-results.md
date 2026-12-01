# CUDA waits: findings, solutions, and results

This document records the findings, code changes, and measured results from the CUDA wait optimization work.
It is written for future study by researchers and students.
All measurements ran on one NVIDIA L4 GPU with PyTorch 2.9.1 and CUDA 12.8.

## 1. Findings

A CUDA synchronization call makes the CPU wait until GPU work finishes.
Common causes in PyTorch code are:

- `tensor.item()` or `float(tensor)` on a CUDA tensor.
- `tensor.tolist()` or `tensor.cpu().numpy()` inside a loop.
- Conditional branches such as `if (~mask).any():` on a CUDA tensor.
- Device-to-host (`D2H`) copies followed by host-to-device (`H2D`) copies inside sample or batch loops.

In the Phase 1 baseline trace of bounded `MUSTARD O0`:

- Total `cudaStreamSynchronize` calls: `847,619` calls (`4,298.24 ms`).
- Total `[CUDA memcpy Device-to-Host]` transfers: `715,457` calls (`722.33 ms`).
- Total `[CUDA memcpy Host-to-Device]` transfers: `132,162` calls (`53.48 ms`).
- `augmentation` region: `62,231.53 ms` host time, `844,621` synchronization calls (`4,277.73 ms`), `131,565` H2D copies, and `713,056` D2H copies.
- `validation scoring` region: `64,898.93 ms` host time, `360` synchronization calls (`4.03 ms`), `330` H2D copies, and `30` D2H copies.
- `forward and backward` region: `767.00 ms` host time, `60` synchronization calls (`0.38 ms`), and `60` D2H copies.
- `metric reads` region: `3.76 ms` host time, `120` synchronization calls (`0.68 ms`), and `120` D2H copies.

Two key facts came from these measurements:

1. Most CUDA synchronization calls came from synthetic anomaly augmentation and per-batch scalar loss reads.
2. Most host time in `validation scoring` (`64.90 s`) came from CPU work outside CUDA, not from CUDA waits. *This CPU work is mostly for synthetic anomaly augmentation during validation scoring.*

## 2. Solutions

We applied **three groups of changes** across the training, evaluation, and online update paths.
Each change keeps the original random draw order, loss math, and causal online order.

### 2.1 Synthetic augmentation split (Phase 2)

- Files: [augmentation.py](../../../../src/methods/augmentation.py), [anomaly_families.py](../../../../src/methods/anomaly_families.py), [model.py](../../../../src/methods/mustard/model.py), [redlamp.py](../../../../src/methods/redlamp.py).
- We kept random choices on the CPU when Python control flow reads them.
- We kept tensor calculations on CUDA when they operate on CUDA tensors.
- We added `include_metadata=False` for `MUSTARD` and `RedLamp` training epochs so training skips unused per-sample metadata construction while keeping class labels and anomaly masks.

### 2.2 Deferred epoch loss reads and branchless loss guards (Phase 3)

- Files: [method_runtime.py](../../../../src/method_runtime.py), [losses.py](../../../../src/methods/mustard/losses.py), [model.py](../../../../src/methods/mustard/model.py), [redlamp.py](../../../../src/methods/redlamp.py), [candi.py](../../../../src/methods/candi.py), [m2n2.py](../../../../src/methods/m2n2.py), [moment.py](../../../../src/methods/moment.py).
- We added `weighted_loss_total` in `src/method_runtime.py`.
- Training and validation epochs collect `(loss.detach(), len(x))` on the device and read all epoch scalar losses together once at the end of the epoch via `torch.stack(...).tolist()`.
- In `src/methods/mustard/losses.py::compute_loss`, we replaced `errors[~mask].mean() if (~mask).any() else errors.mean()` with `torch.where` and `masked_fill` so the CPU does not synchronize on `(~mask).any()` at every step.

### 2.3 Grouped score transfers and online mask updates (Phase 4)

- Files: [method_runtime.py](../../../../src/method_runtime.py), [model.py](../../../../src/methods/mustard/model.py), [score_outputs.py](../../../../src/methods/mustard/score_outputs.py), [online_update.py](../../../../src/methods/mustard/online_update.py), [signature_verification.py](../../../../src/methods/mustard/signature_verification.py), [candi.py](../../../../src/methods/candi.py), [m2n2.py](../../../../src/methods/m2n2.py), [redlamp.py](../../../../src/methods/redlamp.py).
- We added `host_arrays` in `src/method_runtime.py`. It groups device tensors by `(device, dtype)`, flattens and concatenates each group, copies once to CPU, and slices back into NumPy arrays.
- `MUSTARD`, `CANDI`, and `RedLamp` use `host_arrays` to transfer score and auxiliary tensors in one grouped copy per call.
- In `src/methods/mustard/online_update.py` and `src/methods/mustard/signature_verification.py`, `build_pnn_token_mask` builds the boolean mask on CPU from `host_signatures` and transfers the completed mask to the device once instead of indexing a CUDA tensor inside nested Python loops.
- In `src/methods/m2n2.py::update`, recorded-score checks run on the existing host values, and the accepted mask transfers to the device once.

## 3. Results

### 3.1 Profiler synchronization and transfer counts (bounded MUSTARD O0)

| Metric or region                      | Baseline (`o0-regions`) | Optimized (`phase5-regions`) |  Change |
| ------------------------------------- | ------------------------: | -----------------------------: | ------: |
| Total `cudaStreamSynchronize` calls |                   847,619 |                         43,034 |  -94.9% |
| Total `cudaStreamSynchronize` time  |               4,298.24 ms |                      221.16 ms |  -94.9% |
| Total D2H memory copies               |                   715,457 |                          2,225 |  -99.7% |
| Total H2D memory copies               |                   132,162 |                         40,809 |  -69.1% |
| `augmentation` host time            |         **62,231.53 ms** |              **39,517.10 ms** |  -36.5% |
| `augmentation` sync calls           |                   844,621 |                         40,212 |  -95.2% |
| `augmentation` D2H copies           |                   713,056 |                              0 | -100.0% |
| `forward and backward` sync calls   |                        60 |                              0 | -100.0% |
| `validation scoring` host time      |         **64,898.93 ms** |              **64,326.44 ms** |   -0.9% |

### 3.2 Wall time, GPU utilization, and memory

- **Bounded MUSTARD O0 (3 unprofiled runs):**
  - Baseline median: `108.58 s` (range `105.74` to `109.05 s`).
  - Optimized median: `91.47 s` (range `91.25` to `91.66 s`, `-15.8%`).
  - Mean sampled GPU utilization: `4.51%` to `5.06%` (baseline) vs `3.63%` to `3.68%` (optimized).
- **Full MUSTARD O0 (deterministic cuDNN):**
  - Baseline (`repo`): `1,175.47 s`.
  - Optimized (`phase4`): `765.18 s` (`-34.9%`). *Vẫn còn dư địa để optimize tiếp.*
- **Peak allocated CUDA memory (bounded MUSTARD O0):**
  - Unchanged at `142,167,040` bytes (`135.58 MiB`).

### 3.3 Numeric parity and resume checks

- Bounded `MUSTARD O0` and all 10 comparison cases (`mustard_o1`, `mustard_o2`, `mustard_a0`, `mustard_a1`, `mustard_a2`, `redlamp`, `candi`, `m2n2`, `moment`, `moment_linear_probing`) had `score_max_abs == 0.0` across all splits, with identical `selected_epochs` and `point_thresholds`.
- Under deterministic cuDNN, full `MUSTARD O0` produced identical `calibration_sha256` (`1f5e876488b4aae3ff2f6c8aa187747b8aa5de8214085fbd60781aa04c5d3ce4`) on both `repo` and `phase4`.
- Under deterministic cuDNN, interrupt and resume parity passed offline at committed cursor `2` and online at committed cursor `8` on both `repo` and `phase4`.
- Under default non-deterministic cuDNN, full `MUSTARD O0` showed Stage A early-stopping drift (`stage_a` epoch `5` vs `8`, `score_max_abs` up to `0.0114` on test), and interrupt/resume failed parity even on the baseline `repo` revision.
- `git diff --check` passed with exit code `0`.

## 4. Open problems and next experiments

1. **CPU-bound `validation scoring` (`64.33 s`):**
   - `validation scoring` takes most of the bounded run time while using only `3.95 ms` of CUDA synchronization.
   - Next experiment: profile the CPU functions inside `validation scoring` (window scoring, threshold calibration, and evaluation metrics) and move pure array work to vectorized operations or GPU tensors where valid.
2. **Low GPU utilization (`3.63%` to `3.68%`):**
   - Data loading and batch preparation run synchronously on the CPU with zero worker processes.
   - Next experiment: test `num_workers > 0`, pinned host memory (`pin_memory=True`), and larger validation batch sizes, and measure whether GPU utilization rises without breaking determinism.
3. **Default cuDNN non-determinism:**
   - Future parity and resume tests should enable deterministic cuDNN or record non-deterministic tolerance bounds explicitly.
