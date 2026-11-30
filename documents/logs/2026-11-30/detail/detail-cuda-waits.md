---
date: 2026-11-30
topic: Reduce CUDA waits across thesis methods
status: draft for review
revision: 1ec88383672aa7e86c3af277af350a049ecd4271
source_structure: ../structure/structure-cuda-waits.md
---

# Detailed implementation plan for CUDA waits

Reduce CPU waits in CUDA training, scoring, and updates while preserving experiment results.
Follow the [approved phase order](../structure/structure-cuda-waits.md), the [implementation plan](../plan/plan-cuda-waits.md), and the [source audit](../research/research-cuda-waits.md).
Run the steps in order. Complete each phase and its exit check before proceeding.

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
The detailed plan awaits review and a separate request to execute it.

## Phase 1. Establish comparable baselines

### Stage 1. Prepare locally

- [ ] **Git** Record the source revision and worktree state.
- [ ] **Python** Record the local PyTorch version and the result of `torch.cuda.is_available()`.
- [ ] **CLI** Validate the input experiment with `.venv/bin/tsad validate experiment --name smd_mustard_10ep`. Expect a valid plan for the prepared dataset on that checkout.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py tests/test_mustard.py tests/test_offline.py tests/test_online.py tests/test_baselines.py tests/test_artifacts.py`. Record any baseline failures and their dependencies.
- [ ] **YAML** Prepare temporary standalone definitions from the checked-in experiment cells and method profiles. Use the first O0 offline cell, SMD `machine-1-6`, seed 6, original 8 + 2 epochs, and CUDA for the first run. Disable `wandb_logging` and `kaggle_backup`.

### Stage 2. Measure on the remote host

- [ ] **NVIDIA CLI** Run `nvidia-smi` and record GPU model and driver.
- [ ] **Python** Verify CUDA availability in the remote project environment.
- [ ] **Git** Verify that the remote baseline uses the recorded revision.
- [ ] **Python** Verify the prepared-data manifest identity matches the comparison input.
- [ ] **Thesis CLI** Run `.venv/bin/tsad run standalone --name <baseline_o0>`. Expect a successful complete offline run.
- [ ] **Nsight Systems** Trace the same workload with `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --output=<trace> .venv/bin/tsad run standalone --name <baseline_o0>`. Keep the standalone definition for the comparison and allocate fresh outputs.
- [ ] **Profiler** Label batch gathering, host-to-device copy, augmentation, forward and backward, metric reads, validation scoring, and checkpoint writing in a temporary profiling harness. Record CUDA API calls, copies, and host waits per region. Keep the harness outside `src/` so it does not change the run identity.
- [ ] **Python timer** Record at least three unprofiled wall times for identical runs. Exclude warm-up from per-batch statistics and report the median and spread.
- [ ] **PyTorch** Record peak allocated device memory for the measured region.
- [ ] **CLI** Capture bounded baseline cases for O1/O2 stage A, MUSTARD A0/A1/A2, RedLamp fit and scoring, CANDI and M2N2 fit and adaptation, and MOMENT linear probing and zero-shot. Use an actual update and a gray-zone verification case where relevant. Use a same-revision offline parent for each online run that requires one.
- [ ] **Python** Export comparison values for loss terms, masks, RNG state, stage and epoch selection, score arrays, thresholds, online decisions, and result schema. Use repeat runs on this host to establish numeric tolerances before evaluating the changes.

**Exit check.** One complete O0 baseline and the bounded cases have valid comparison records.
The trace distinguishes host synchronization from CPU work, such as I/O or metric calculation.
Keep the existing CUDA workload and source profiles available through Phase 5.

## Phase 2. Reduce waits in shared augmentation

### Stage 1. Move each operation to the device that consumes its result

- [ ] **Pytest** Extend `tests/test_augmentation.py` with a fixed-seed reference for all retained families. Compare class labels, injected values, segment positions, channel lists, masks, class rotation, and the final CPU generator state. Check a short window and preservation of the caller's input.
- [ ] **PyTorch** In `src/methods/augmentation.py`, change `_sample_segment_bounds()` to read segment integers on the CPU. Preserve range endpoints and draw order.
- [ ] **PyTorch** In `_sample_affected_channels()`, keep channel count, permutation, sorting, and conversion to a Python list on the CPU. Preserve sorted selection and draw order.
- [ ] **PyTorch** In `_sample_class_labels()` and `apply()`, run class permutation on the CPU and use the host class sequence for the loop. Transfer the final label tensor once to `x.device` for supervision. Preserve dtype and class rotation.
- [ ] **PyTorch** In `src/methods/anomaly_families.py`, use CPU draws for values that control Python indices or branches. Check spike, speedup, cutoff, scale, and mixture selection against the same RNG stream.
- [ ] **PyTorch** In the noise, averaging, and cutoff families, keep arithmetic values as device scalars where the same dtype, output, and gradients can be preserved. Keep host conversion for any required legacy metadata. Test the contextual family with no outside segment before replacing its device-dependent branch.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py` locally. Repeat the fixed-seed comparisons on CUDA.

### Stage 2. Skip detailed metadata at its source

- [ ] **Pytest** Pin the default `augment()` output and RedLamp's fallback when `cell_mask` is absent in `tests/test_augmentation.py` and `tests/test_baselines.py`.
- [ ] **Python** Add an optional keyword `include_metadata: bool = True` to `augment()` in `src/methods/augmentation.py`. Keep existing arguments, validation, and default result fields.
- [ ] **Python** Use the metadata option in the injector and family helpers before scalar reads or changed-position calculations. Preserve classification labels, anomaly and cell masks, and class rotation in both modes.
- [ ] **Python** Update MUSTARD `_augment()` in `src/methods/mustard/model.py` to request the reduced output. Keep its CUDA transfer, augmentation order, and return structure.
- [ ] **Python** Use `cell_mask` on RedLamp's native reduced-output path. Preserve `_batch_loss()` support for callers that provide legacy position metadata.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_augmentation.py tests/test_baselines.py tests/test_mustard.py`. Check equivalent reduced and default tensors and matching RNG state.
- [ ] **CLI** Run the complete O0 workload on CUDA.
- [ ] **Profiler** Compare augmentation waits with Phase 1.

**Exit check.** The optimized path performs fewer host reads during injection and matches seeded outputs and metadata contracts.
If a family changes its output beyond the reference tolerance, keep its existing arithmetic and isolate the change to control values or metadata.

## Phase 3. Reduce offline training waits

### Stage 1. Read loss values in groups

- [ ] **Pytest** Add an uneven-batch loss case in `tests/test_mustard.py` with a missing optional term in one batch. Assert total weighting, per-term counts, and unchanged selection at a tie.
- [ ] **Pytest** Add an uneven-batch loss case in `tests/test_baselines.py` for each fitting method. Include RedLamp's skipped singleton.
- [ ] **PyTorch** In MUSTARD `_epoch()`, retain detached loss scalars and batch lengths in order. Stack compatible scalar groups and copy them at the end of the epoch or a bounded chunk. Replay the existing ordered Python double-precision sum. Preserve conditional term counts and returned Python numbers.
- [ ] **PyTorch** Apply the same accumulation rule in CANDI, M2N2, MOMENT linear probing, and RedLamp `_epoch()`. Keep each method's empty-input, skipped-batch, and validation behavior. Leave MOMENT zero-shot on its scoring path.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_baselines.py tests/test_offline.py`. Check loss histories and selected checkpoint against the reference.

### Stage 2. Keep reductions on CUDA

- [ ] **Pytest** Compare reconstruction loss and gradients for a mixed mask, an all-clean mask, and an all-anomalous mask in `tests/test_mustard.py`.
- [ ] **PyTorch** In `src/methods/mustard/losses.py::compute_loss`, convert the reconstruction branch to a masked sum divided by the clean count. Clamp that divisor to at least one. Select the existing full mean when the clean count is zero using a tensor operation. Mask excluded values without multiplying them by zero.
- [ ] **Profiler** Measure O1 point loss, O2 contrastive loss, and training-time memory initialization separately. Inspect `_balanced_score_loss()`, `_contrastive()`, `_initialize_memory()`, `_calibrate_radii()`, and `retrieval.py::_kmeans`.
- [ ] **PyTorch** Change those optional paths only where trace evidence warrants work and an equivalent implementation fits. Preserve absent O1 terms, O2 anchors and denominators, prototype order and empty-cluster fallback, codeword counts, and q99 radii. Record the reason for each retained conditional path.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_offline.py` after the reduction changes.
- [ ] **Profiler** Compare loss collection and loss-reduction waits on CUDA.

**Exit check.** Reported values and discrete checkpoint selections match the baseline. The profile shows fewer waits in loss collection and shared reduction.

## Phase 4. Reduce repeated scoring and update transfers

### Stage 1. Group score transfers

- [ ] **Pytest** Pin key names, shapes, dtypes, and values for the main, auxiliary, and uncertainty scores in `tests/test_mustard.py`, `tests/test_baselines.py`, and `tests/test_offline.py`.
- [ ] **PyTorch** In MUSTARD `score()`, `_triage_scores()`, and `score_outputs.uncertainty()`, finish the required device calculations before host conversion. Pack fields with compatible dtypes into bounded groups. Restore each array's original shape and type before producing the score record. Preserve requested-field and variant rules.
- [ ] **PyTorch** In CANDI `score()` and the reference-building helpers, finish the score and latent calculations before their transfers. Keep CPU float64 covariance and cutoff calculations.
- [ ] **PyTorch** In RedLamp `_components()`, compute reconstruction error and class probabilities before their transfers. Preserve calibrated class selection and endpoint alignment.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_baselines.py tests/test_mustard.py tests/test_scoring.py tests/test_offline.py`. Verify the existing M2N2 and MOMENT NumPy score boundaries as well.

### Stage 2. Remove duplicate transfers during online updates

- [ ] **Pytest** Pin recurrent signatures, non-overlap, anomaly exclusion, empty masks, score-before-update, and allowed parameter updates in `tests/test_mustard.py` and `tests/test_online.py`.
- [ ] **PyTorch** In `signature_verification.py` and `online_update.py::_verified_entries`, materialize each signature's CPU representation once per verification cycle. Reuse it for recurrence and mask construction.
- [ ] **PyTorch** Transfer each completed mask as one tensor before combining with the known-anomaly mask on its device. Keep the original signature tensor for A2 contrastive calculations.
- [ ] **Pytest** Pin M2N2 online behavior with no normal points, values at the threshold, and nonfinite recorded scores. Assert that a rejected update leaves parameters unchanged.
- [ ] **Python** In `src/methods/m2n2.py::update`, compute recorded-score alignment, finiteness, and normal count on the existing host values. Match the original score dtype and strict comparison, including threshold rounding.
- [ ] **PyTorch** Transfer the accepted M2N2 mask once. Preserve the whole-window masked mean, trend-before-score behavior, and finite-loss guard.
- [ ] **Profiler** Inspect the remaining waits in MUSTARD A2 `contrastive.py`, CANDI routing and gradient clipping, and the MUSTARD and M2N2 pre-step guards. Keep guard failure behavior, causal score order, and update outputs. Defer a wait when removing it would change these contracts.
- [ ] **Pytest** Run `.venv/bin/python -m pytest -q tests/test_mustard.py tests/test_baselines.py tests/test_online.py`.
- [ ] **Profiler** Verify the grouped score transfers and online mask transfers on CUDA.

**Exit check.** Scores and decisions match the reference, and affected transfers take fewer synchronization calls.
Keep score → record → update order, checkpoint cadence, and calibration replay order.

## Phase 5. Verify and report

### Stage 1. Check behavior

- [ ] **Pytest** Run `.venv/bin/python -m pytest -q`. Compare any failures with the Phase 1 baseline and list unresolved checks.
- [ ] **CLI** Run `.venv/bin/tsad run experiment --name smd_mustard_cpu_smoke --smoke`. Expect a successful CPU experiment with valid artifacts.
- [ ] **CLI** Generate required offline parents at the optimized revision for its online runs.
- [ ] **CLI** Run the Phase 1 comparison workloads at the optimized revision using fresh run identities.
- [ ] **CLI** Interrupt and resume a representative offline run at an epoch boundary within each revision. Verify equivalent final outputs against uninterrupted runs.
- [ ] **CLI** Interrupt and resume a representative adaptive online run within each revision. Verify the committed cursor, recorded prefix, RNG and optimizer continuity, and final results.

### Stage 2. Assess performance and review the diff

- [ ] **Profiler** Compare host waits and transfer counts for corresponding regions.
- [ ] **Python timer** Compare at least three unprofiled wall times with the Phase 1 median and spread.
- [ ] **PyTorch** Compare peak allocated CUDA memory by workload.
- [ ] **Git** Run `git diff --check`.
- [ ] **Git** Review the diff against the planned files and the repository's Python semantic checklist.
- [ ] **Markdown** Record changed paths, confirmed waits removed, measurements, regressions, and unresolved cases per method.

**Exit check.** Preserve results and resume behavior. Keep changes whose wait reduction is measured and whose speed and memory effects meet the baseline checks. Revert a failing change in isolation and rerun its checks.

## Rollout and remaining dependencies

The plan requires no new public configuration or artifact migration.
Keep annotations and temporary experiment definitions separate from normal runs.
Use the revision that wrote a state file to resume that run.
A material change to numeric results, threshold decisions, or failure behavior needs its own decision before it is adopted.
The remote host, its CUDA tools, and any required cached MOMENT weights must be available for the relevant checks.
