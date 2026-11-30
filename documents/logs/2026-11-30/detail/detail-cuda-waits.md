---
date: 2026-11-30
topic: Reduce CUDA waits across thesis methods
status: execution in progress
revision: 1ec88383672aa7e86c3af277af350a049ecd4271
source_structure: ../structure/structure-cuda-waits.md
---

# Detailed implementation plan for CUDA waits

Reduce CPU waits in CUDA training, scoring, and updates while preserving experiment results.
Follow the [approved phase order](../structure/structure-cuda-waits.md), the [implementation plan](../plan/plan-cuda-waits.md), and the [source audit](../research/research-cuda-waits.md).
Run the steps in order. Complete each phase and its exit check before proceeding.

## Execution record

- Baseline source is `9685b536fbcb68f2e273b9266ac79bdc21c4093e`. The header revision identifies the earlier research.
- Local PyTorch 2.9.1 reported CUDA unavailable. The CLI validated 18 runs. The focused suite had 72 passes and three MOMENT failures because the pinned snapshot was absent from the local cache.
- The remote workspace is `/workspace/tsad-cuda-waits.ePEkb3`. The L4 passed a CUDA tensor check with PyTorch 2.9.1+cu128. The prepared SMD manifest matched the local hash.
- The complete O0 run exited successfully in 1209.63 seconds with W&B and Kaggle disabled. Its log is `baseline-o0.log` in the remote workspace.
- SSH access recovered. The Nsight capture of the full O0 configuration is `o0-sample.nsys-rep`. It captures 20 seconds after a 30-second delay and stops the profiling copy with SIGINT.
- The instrumented companion uses the same method and device with caps of 512 train windows and 128 validation and test windows. Its trace is `o0-regions.nsys-rep`. The per-region report is `region-waits-indexed.csv`.
- In the instrumented run, augmentation made 844,621 CUDA synchronization calls and batch gathering made zero. Validation scoring took 64.90 seconds of host time, including work outside CUDA. These timings include profiler overhead.
- The unprofiled repeats use the instrumented companion's bounded configuration with instrumentation removed. Use the same bounds for the optimized repeats and retain the complete O0 run as a separate comparison.
- The unprofiled repeats were 105.74, 108.58, and 109.05 seconds. The labeled run peaked at 142,167,040 allocated CUDA bytes.
- The comparison export contains 22 successful runs. All three O0 repeats produced identical point scores and epoch records. Mean sampled GPU utilization was 5.1%, 4.9%, and 4.5%. Controlled CUDA cases exercised real A1 and A2 verification updates and a CANDI update. The bounded M2N2 run made 32 updates. Both pinned MOMENT cases completed in a separate environment.
- The managed checkout could not be written within the sandbox. Implementation uses the thesis checkout and preserves the existing `pyproject.toml` edit.
- Phase 2 local augmentation checks passed. Three local MOMENT tests still require the pinned weight cache. All 49 focused tests passed on the remote host, including CUDA and MOMENT. The complete O0 comparison ran in the isolated `optimized` checkout.
- The optimized Phase 2 O0 run finished in 728.08 seconds versus 1209.63 seconds for the baseline. This single pair shows 39.8% less wall time. Stage A selected epoch 8 instead of 5. Stage B selected epoch 1 in both runs. This run pair did not pass the exact checkpoint parity check.
- On CUDA, baseline and optimized injection matched exactly for all 74 batches and 18,932 windows in the first training epoch. The comparison checked injected values, labels, both masks, class rotation, and CPU RNG state.
- Two first-epoch replays of unchanged baseline code with default CUDA settings began with identical weights and ended with different weights. With deterministic cuDNN enabled only for diagnosis, baseline and optimized first-epoch weights and loss records matched exactly. Production settings did not change.

- Phase 3 grouped loss reads in all five CUDA trainers and changed the shared MUSTARD reconstruction reduction.
- The remote Phase 3 focused suite passed 61 tests. The local suite had the same three missing MOMENT weight failures as the baseline.
- In bounded O0, metric synchronization calls decreased from 120 to 80. Forward and backward calls decreased from 60 to zero.
- The bounded Phase 3 O0 scores, thresholds, metrics, and selected epochs matched Phase 2 exactly. The largest logged loss difference was 0.000732421875.
- O1 point loss and O2 contrastive loss each took about 0.1% of the traced host time. Memory initialization took 3.1–3.4%. We kept the optional paths to preserve their selection rules.

- Phase 4 grouped score copies and reused host signatures. M2N2 now makes its eligibility decision on the CPU and copies one mask.
- The remote score suite passed 68 tests. The remote online suite passed 70 tests after transfer of the SMD machine-1-1 fixture.
- In controlled tests, MUSTARD scoring synchronization calls decreased from 560 to 352 across 16 scores. Verification mask calls decreased from 336 to 16 across 16 masks.
- CANDI scoring calls decreased from 4 to 2 for one score. M2N2 update calls decreased from 6 to 4 for one update. CANDI updates and MUSTARD projector updates retained their guards.
- Update decisions matched. One A2 loss differed by 0.000000059604644775390625 in the default diagnostic pair. A fixed-seed diagnostic with deterministic cuDNN matched all four update records exactly.

- Phase 5 ran the full local suite and the CPU smoke run. The smoke run passed. The four configuration-test failures also occurred on the baseline revision.
- The worktree CLI test passed after installation of its entry point. The remote focused suites passed the MOMENT tests. The local transfer of the pinned weight cache did not complete.
- Revision-matched offline parents are available for all required online cases.
- Final full O0 completed in 756.11 seconds. Stage A selected epoch 8. The baseline selected epoch 5. The largest test score difference was 0.011409233789891005.
- The initial SSH connection timed out. The GPU completed the full run. The remaining comparison runs use a remote job that continues after a connection closes.

## Resume point

The [study note](../research/study-cuda-waits.md) gives the verified comparison and the open checks.
The bounded Phase 2 profiler comparison is complete.
Augmentation synchronization calls decreased from 844,621 to 40,212.
The two bounded runs produced identical scores, thresholds, metrics, and selected epochs.
Both profiler reports are in `/workspace/tsad-cuda-waits.ePEkb3`.
The default full CUDA run selected a different Stage A checkpoint.
Keep this difference open when you review the Phase 2 exit check.
Phase 3 passed its bounded score and checkpoint checks.
Phase 4 passed the focused score and online contract checks.
Phase 5 is measuring the final CUDA workloads.
Full CUDA checkpoint parity with default settings remains open.

## Scope and contracts

The CUDA methods are MUSTARD, CANDI, M2N2, MOMENT, and RedLamp.
Isolation Forest, KMeansAD, and STUMPY remain CPU methods and receive regression checks.
Current waits include CPU → CUDA → Python round trips in augmentation, per-batch metric reads, dynamic CUDA masks, repeated score transfers, and required state and score boundaries.
Avoid repeated transfers within a boundary. Keep the current NumPy score records, pre-update scoring order, method definitions, precision, RNG streams, CLI, artifact formats, and checkpoint cadence.
Keep loader workers and input staging settings fixed during this comparison.

The local machine has no CUDA device.
Run the Phase 1 local checks while the remote host is being prepared.
Pause at the first remote step until the host is available.
Use an isolated output directory and disable W&B and Kaggle for comparison runs.
The user requested execution and the remote host is available.

## Phase 1. Establish comparable baselines

### Stage 1. Prepare locally

- [x] **Git** Record the source revision and worktree state.
- [x] **Python** Record the local PyTorch version and the result of `torch.cuda.is_available()`.
- [x] **CLI** Validate the input experiment with `.venv/bin/tsad validate experiment --name smd_mustard_10ep`. Expect a valid plan for the prepared dataset on that checkout.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py tests/test_mustard.py tests/test_offline.py tests/test_online.py tests/test_baselines.py tests/test_artifacts.py`. Record any baseline failures and their dependencies.
- [x] **YAML** Prepare temporary standalone definitions from the checked-in experiment cells and method profiles. Use the first O0 offline cell, SMD `machine-1-6`, seed 6, original 8 + 2 epochs, and CUDA for the first run. Disable `wandb_logging` and `kaggle_backup`.

### Stage 2. Measure on the remote host

- [x] **NVIDIA CLI** Run `nvidia-smi` and record GPU model and driver.
- [x] **Python** Verify CUDA availability in the remote project environment.
- [x] **Git** Verify that the remote baseline uses the recorded revision.
- [x] **Python** Verify the prepared-data manifest identity matches the comparison input.
- [x] **Thesis CLI** Run `.venv/bin/tsad run standalone --name <baseline_o0>`. Expect a successful complete offline run.
- [x] **Nsight Systems** Trace the same workload with `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --output=<trace> .venv/bin/tsad run standalone --name <baseline_o0>`. Keep the standalone definition for the comparison and allocate fresh outputs.
- [x] **Profiler** Label batch gathering, host-to-device copy, augmentation, forward and backward, metric reads, validation scoring, and checkpoint writing in a temporary profiling harness. Record CUDA API calls, copies, and host waits per region. Keep the harness outside `src/` so it does not change the run identity.
- [x] **Python timer** Record at least three unprofiled wall times for identical runs. Exclude warm-up from per-batch statistics and report the median and spread.
- [x] **PyTorch** Record peak allocated device memory for the measured region.
- [x] **CLI** Capture bounded baseline cases for O1/O2 stage A, MUSTARD A0/A1/A2, RedLamp fit and scoring, CANDI and M2N2 fit and adaptation, and MOMENT linear probing and zero-shot. Use an actual update and a gray-zone verification case where relevant. Use a same-revision offline parent for each online run that requires one.
- [x] **Python** Export comparison values for loss terms, masks, RNG state, stage and epoch selection, score arrays, thresholds, online decisions, and result schema. Use repeat runs on this host to establish numeric tolerances before evaluating the changes.

**Exit check.** One complete O0 baseline and the bounded cases have valid comparison records.
The trace distinguishes host synchronization from CPU work, such as I/O or metric calculation.
Keep the existing CUDA workload and source profiles available through Phase 5.

## Phase 2. Reduce waits in shared augmentation

### Stage 1. Move each operation to the device that consumes its result

- [x] **Pytest** Extend `tests/test_augmentation.py` with a fixed-seed reference for all retained families. Compare class labels, injected values, segment positions, channel lists, masks, class rotation, and the final CPU generator state. Check a short window and preservation of the caller's input.
- [x] **PyTorch** In `src/methods/augmentation.py`, change `_sample_segment_bounds()` to read segment integers on the CPU. Preserve range endpoints and draw order.
- [x] **PyTorch** In `_sample_affected_channels()`, keep channel count, permutation, sorting, and conversion to a Python list on the CPU. Preserve sorted selection and draw order.
- [x] **PyTorch** In `_sample_class_labels()` and `apply()`, run class permutation on the CPU and use the host class sequence for the loop. Transfer the final label tensor once to `x.device` for supervision. Preserve dtype and class rotation.
- [x] **PyTorch** In `src/methods/anomaly_families.py`, use CPU draws for values that control Python indices or branches. Check spike, speedup, cutoff, scale, and mixture selection against the same RNG stream.
- [x] **PyTorch** In the noise, averaging, and cutoff families, keep arithmetic values as device scalars where the same dtype, output, and gradients can be preserved. Keep host conversion for any required legacy metadata. Test the contextual family with no outside segment before replacing its device-dependent branch.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py` locally. Repeat the fixed-seed comparisons on CUDA.

### Stage 2. Skip detailed metadata at its source

- [x] **Pytest** Pin the default `augment()` output and RedLamp's fallback when `cell_mask` is absent in `tests/test_augmentation.py` and `tests/test_baselines.py`.
- [x] **Python** Add an optional keyword `include_metadata: bool = True` to `augment()` in `src/methods/augmentation.py`. Keep existing arguments, validation, and default result fields.
- [x] **Python** Use the metadata option in the injector and family helpers before scalar reads or changed-position calculations. Preserve classification labels, anomaly and cell masks, and class rotation in both modes.
- [x] **Python** Update MUSTARD `_augment()` in `src/methods/mustard/model.py` to request the reduced output. Keep its CUDA transfer, augmentation order, and return structure.
- [x] **Python** Use `cell_mask` on RedLamp's native reduced-output path. Preserve `_batch_loss()` support for callers that provide legacy position metadata.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py tests/test_baselines.py tests/test_mustard.py`. Check equivalent reduced and default tensors and matching RNG state.
- [x] **CLI** Run the complete O0 workload on CUDA.
- [x] **Profiler** Compare augmentation waits with Phase 1.

**Exit check.** The optimized path performs fewer host reads during injection and matches seeded outputs and metadata contracts.
If a family changes its output beyond the reference tolerance, keep its existing arithmetic and isolate the change to control values or metadata.

## Phase 3. Reduce offline training waits

### Stage 1. Read loss values in groups

- [x] **Pytest** Add an uneven-batch loss case in `tests/test_mustard.py` with a missing optional term in one batch. Assert total weighting, per-term counts, and unchanged selection at a tie.
- [x] **Pytest** Add an uneven-batch loss case in `tests/test_baselines.py` for each fitting method. Include RedLamp's skipped singleton.
- [x] **PyTorch** In MUSTARD `_epoch()`, retain detached loss scalars and batch lengths in order. Stack compatible scalar groups and copy them at the end of the epoch or a bounded chunk. Replay the existing ordered Python double-precision sum. Preserve conditional term counts and returned Python numbers.
- [x] **PyTorch** Apply the same accumulation rule in CANDI, M2N2, MOMENT linear probing, and RedLamp `_epoch()`. Keep each method's empty-input, skipped-batch, and validation behavior. Leave MOMENT zero-shot on its scoring path.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_baselines.py tests/test_offline.py`. Check loss histories and selected checkpoint against the reference.

### Stage 2. Keep reductions on CUDA

- [x] **Pytest** Compare reconstruction loss and gradients for a mixed mask, an all-clean mask, and an all-anomalous mask in `tests/test_mustard.py`.
- [x] **PyTorch** In `src/methods/mustard/losses.py::compute_loss`, convert the reconstruction branch to a masked sum divided by the clean count. Clamp that divisor to at least one. Select the existing full mean when the clean count is zero using a tensor operation. Mask excluded values without multiplying them by zero.
- [x] **Profiler** Measure O1 point loss, O2 contrastive loss, and training-time memory initialization separately. Inspect `_balanced_score_loss()`, `_contrastive()`, `_initialize_memory()`, `_calibrate_radii()`, and `retrieval.py::_kmeans`.
- [x] **PyTorch** Change those optional paths only where trace evidence warrants work and an equivalent implementation fits. Preserve absent O1 terms, O2 anchors and denominators, prototype order and empty-cluster fallback, codeword counts, and q99 radii. Record the reason for each retained conditional path.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_offline.py` after the reduction changes.
- [x] **Profiler** Compare loss collection and loss-reduction waits on CUDA.

**Exit check.** Reported values and discrete checkpoint selections match the baseline. The profile shows fewer waits in loss collection and shared reduction.

## Phase 4. Reduce repeated scoring and update transfers

### Stage 1. Group score transfers

- [x] **Pytest** Pin key names, shapes, dtypes, and values for the main, auxiliary, and uncertainty scores in `tests/test_mustard.py`, `tests/test_baselines.py`, and `tests/test_offline.py`.
- [x] **PyTorch** In MUSTARD `score()`, `_triage_scores()`, and `score_outputs.uncertainty()`, finish the required device calculations before host conversion. Pack fields with compatible dtypes into bounded groups. Restore each array's original shape and type before producing the score record. Preserve requested-field and variant rules.
- [x] **PyTorch** In CANDI `score()` and the reference-building helpers, finish the score and latent calculations before their transfers. Keep CPU float64 covariance and cutoff calculations.
- [x] **PyTorch** In RedLamp `_components()`, compute reconstruction error and class probabilities before their transfers. Preserve calibrated class selection and endpoint alignment.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_baselines.py tests/test_mustard.py tests/test_scoring.py tests/test_offline.py`. Verify the existing M2N2 and MOMENT NumPy score boundaries as well.

### Stage 2. Remove duplicate transfers during online updates

- [x] **Pytest** Pin recurrent signatures, non-overlap, anomaly exclusion, empty masks, score-before-update, and allowed parameter updates in `tests/test_mustard.py` and `tests/test_online.py`.
- [x] **PyTorch** In `signature_verification.py` and `online_update.py::_verified_entries`, materialize each signature's CPU representation once per verification cycle. Reuse it for recurrence and mask construction.
- [x] **PyTorch** Transfer each completed mask as one tensor before combining with the known-anomaly mask on its device. Keep the original signature tensor for A2 contrastive calculations.
- [x] **Pytest** Pin M2N2 online behavior with no normal points, values at the threshold, and nonfinite recorded scores. Assert that a rejected update leaves parameters unchanged.
- [x] **Python** In `src/methods/m2n2.py::update`, compute recorded-score alignment, finiteness, and normal count on the existing host values. Match the original score dtype and strict comparison, including threshold rounding.
- [x] **PyTorch** Transfer the accepted M2N2 mask once. Preserve the whole-window masked mean, trend-before-score behavior, and finite-loss guard.
- [x] **Profiler** Inspect the remaining waits in MUSTARD A2 `contrastive.py`, CANDI routing and gradient clipping, and the MUSTARD and M2N2 pre-step guards. Keep guard failure behavior, causal score order, and update outputs. Defer a wait when removing it would change these contracts.
- [x] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_baselines.py tests/test_online.py`.
- [x] **Profiler** Verify the grouped score transfers and online mask transfers on CUDA.

**Exit check.** Scores and decisions match the reference, and affected transfers take fewer synchronization calls.
Keep score → record → update order, checkpoint cadence, and calibration replay order.

## Phase 5. Verify and report

### Stage 1. Check behavior

- [x] **Pytest** Run `.venv/bin/python -m pytest -q`. Compare any failures with the Phase 1 baseline and list unresolved checks.
- [x] **CLI** Run `.venv/bin/tsad run experiment --name smd_mustard_cpu_smoke --smoke`. Expect a successful CPU experiment with valid artifacts.
- [x] **CLI** Generate required offline parents at the optimized revision for its online runs.
- [x] **CLI** Run the Phase 1 comparison workloads at the optimized revision using fresh run identities.
- [x] **CLI** Interrupt and resume a representative offline run at an epoch boundary within each revision. Verify equivalent final outputs against uninterrupted runs.
- [x] **CLI** Interrupt and resume a representative adaptive online run within each revision. Verify the committed cursor, recorded prefix, RNG and optimizer continuity, and final results.

### Stage 2. Assess performance and review the diff

- [x] **Profiler** Compare host waits and transfer counts for corresponding regions.
- [x] **Python timer** Compare at least three unprofiled wall times with the Phase 1 median and spread.
- [x] **PyTorch** Compare peak allocated CUDA memory by workload.
- [x] **Git** Run `git diff --check`.
- [x] **Git** Review the diff against the planned files and the repository's Python semantic checklist.
- [x] **Markdown** Record changed paths, confirmed waits removed, measurements, regressions, and unresolved cases per method.

**Exit check.** Preserve results and resume behavior. Keep changes whose wait reduction is measured and whose speed and memory effects meet the baseline checks. Revert a failing change in isolation and rerun its checks.

## Verification record (Phase 5)

### Changed paths

- `src/method_runtime.py` (`weighted_loss_total`, `host_arrays`)
- `src/methods/anomaly_families.py`
- `src/methods/augmentation.py`
- `src/methods/candi.py`
- `src/methods/m2n2.py`
- `src/methods/moment.py`
- `src/methods/mustard/losses.py`
- `src/methods/mustard/model.py`
- `src/methods/mustard/online_update.py`
- `src/methods/mustard/score_outputs.py`
- `src/methods/mustard/signature_verification.py`
- `src/methods/redlamp.py`
- `tests/test_augmentation.py`
- `tests/test_baselines.py`
- `tests/test_mustard.py`

### Confirmed waits removed and region comparison (bounded MUSTARD O0)

- Total `cudaStreamSynchronize` (`nsys stats`): `847,619` calls (`4,298.24 ms`) -> `43,034` calls (`221.16 ms`, `-94.9%`).
- Total `[CUDA memcpy Device-to-Host]`: `715,457` calls (`722.33 ms`) -> `2,225` calls (`3.78 ms`, `-99.7%` count).
- Total `[CUDA memcpy Host-to-Device]`: `132,162` calls (`53.48 ms`) -> `40,809` calls (`20.94 ms`, `-69.1%` count).
- `augmentation` region: `host_ms` `62,231.53 -> 39,517.10`, `cuda_calls` `3,789,011 -> 1,819,324`, `sync_calls` `844,621 -> 40,212`, `sync_ms` `4,277.73 -> 201.94`, `h2d_copies` `131,565 -> 40,212`, `d2h_copies` `713,056 -> 0`.
- `validation scoring` region: `host_ms` `64,898.93 -> 64,326.44`, `sync_calls` `360 -> 360` (`4.03 ms -> 3.95 ms`).
- `forward and backward` region: `host_ms` `767.00 -> 710.15`, `sync_calls` `60 -> 0` (`0.38 ms -> 0.0 ms`), `d2h_copies` `60 -> 0`.
- `metric reads` region: `sync_calls` `120 -> 80` (`0.68 ms -> 0.29 ms`), `d2h_copies` `120 -> 80`.

### Timing, memory, and parity measurements

- Bounded MUSTARD O0 unprofiled wall time (3 runs):
  - Baseline (`o0-timing`): `[105.74, 108.58, 109.05] s`, median `108.58 s`.
  - Optimized (`phase5-timing`): `[91.47, 91.66, 91.25] s`, median `91.47 s` (`-15.8%`).
- Full MUSTARD O0 deterministic cuDNN run:
  - Baseline (`repo`): `1,175.47 s`, `calibration_sha256` `1f5e876488b4aae3ff2f6c8aa187747b8aa5de8214085fbd60781aa04c5d3ce4`.
  - Optimized (`phase4`): `765.18 s` (`-34.9%`), `calibration_sha256` `1f5e876488b4aae3ff2f6c8aa187747b8aa5de8214085fbd60781aa04c5d3ce4` (exact match).
- Peak allocated CUDA memory (`peak_cuda_allocated_bytes` on bounded MUSTARD O0): `142,167,040` bytes (`135.58 MiB`) in both baseline (`o0-regions.log`) and optimized (`phase5-regions.log`).
- Parity across bounded MUSTARD O0 and 10 comparison cases (`mustard_o1`, `mustard_o2`, `mustard_a0`, `mustard_a1`, `mustard_a2`, `redlamp`, `candi`, `m2n2`, `moment`, `moment_linear_probing`): `score_max_abs == 0.0` across all splits, with identical `selected_epochs` and `point_thresholds`.
- Interrupt/resume parity (under deterministic cuDNN): offline passed at committed cursor `2` and online passed at committed cursor `8` on both `repo` and `phase4`.

### Regressions and unresolved cases

- Mean sampled GPU utilization on bounded MUSTARD O0 dropped from `4.51–5.06%` to `3.63–3.68%` because `validation scoring` (`64.33 s` host time, only `3.95 ms` CUDA sync) remains CPU-bound outside CUDA.
- Default non-deterministic cuDNN causes Stage A early stopping drift on full MUSTARD O0 (`stage_a` epoch `5` vs `8`, `score_max_abs` up to `0.0114` on test) and breaks interrupt/resume parity even on the baseline `repo` revision.
- `git diff --check` in the worktree passed with exit code `0` and no whitespace issues.

## Rollout and remaining dependencies

The plan requires no new public configuration or artifact migration.
Keep annotations and temporary experiment definitions separate from normal runs.
Use the revision that wrote a state file to resume that run.
A material change to numeric results, threshold decisions, or failure behavior needs its own decision before it is adopted.
The remote host, its CUDA tools, and any required cached MOMENT weights must be available for the relevant checks.
