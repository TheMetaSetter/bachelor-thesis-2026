# Implementation structure for CUDA wait reductions

The user approved this phase order.
CUDA measurement awaits the remote host.
See the [implementation plan](../plan/plan-cuda-waits.md), [source audit](../research/research-cuda-waits.md), and [detailed checklist](../detail/detail-cuda-waits.md).
Complete each phase and its exit check before starting the next phase.

## Phase 1. Establish comparable baselines

### Stage 1. Prepare one CUDA workload

- [ ] **Git** Record the source revision and worktree status.
- [ ] **Python** Record the PyTorch, CUDA, and data versions.
- [ ] **NVIDIA CLI** Record the GPU model.
- [ ] **YAML** Create an isolated standalone copy of the first offline O0 cell from `smd_mustard_10ep`.
- [ ] **Thesis CLI** Run O0 with its original 8 + 2 epochs.
- [ ] **NVIDIA Nsight Systems** Capture a short trace around representative batches.
- [ ] **Profiler** Label batch creation, CUDA transfer, sampling and injection, model computation, metric reads, validation, and checkpoint writes.
- [ ] **Python timing** Record repeated wall times outside profiler collection.
- [ ] **PyTorch CUDA metrics** Record peak device memory.

### Stage 2. Capture cases for the later phases

- [ ] **Thesis CLI** Validate one bounded combination for each additional CUDA training or scoring path.
- [ ] **Profiler** Capture separate examples of MUSTARD O1/O2 stage A, A1/A2 verification, and each neural baseline.
- [ ] **Pytest** Record the existing status of augmentation, method, offline, online, and artifact tests.
- [ ] **Python** Record score fields, thresholds, selected stage and epoch, seeded state, and online decisions for the comparisons.

Exit check. The baseline records the cost by region and retains enough run evidence to compare results.
Separate warm-up, training, validation, and disk work.
Keep the machine, seeds, profile settings, and workload fixed between measurements.

## Phase 2. Remove augmentation round trips

### Stage 1. Keep host decisions on the host

- [ ] **Pytest** Pin the current spec for fixed-seed class assignment, family choice, segment bounds, channels, masks, and final CPU RNG state.
- [ ] **Python and PyTorch** Draw Python-only indices and class choices directly on the CPU in the current order.
- [ ] **PyTorch** Keep tensor-only anomaly coefficients on the device when the same arithmetic can be preserved.
- [ ] **Pytest** Compare all supported anomaly families at fixed seeds.

### Stage 2. Avoid metadata work where callers do not need it

- [ ] **Pytest** Pin default augmentation metadata and RedLamp's fallback with a missing cell mask.
- [ ] **Python** Provide a metadata option at the augmentation boundary.
- [ ] **Python** Skip building detailed metadata on the MUSTARD path while keeping masks, labels, and rotation offset.
- [ ] **Pytest** Check short windows, clean windows, all families, and the RedLamp fallback.
- [ ] **Thesis CLI** Run the same O0 workload to completion.
- [ ] **Profiler** Compare augmentation waits and end-to-end time.

Exit check. The trace shows fewer augmentation waits.
Seeded behavior, masks, and required metadata match.
Revert or narrow the stage if the results or reproducible performance regress.

## Phase 3. Reduce waits in offline training

### Stage 1. Defer epoch statistics

- [ ] **Pytest** Pin metric totals for unequal batch sizes, optional loss terms, and RedLamp's skipped singleton.
- [ ] **PyTorch** Buffer detached batch loss scalars for MUSTARD, CANDI, M2N2, MOMENT linear probing, and RedLamp.
- [ ] **Python** Convert loss values in groups at reporting boundaries while preserving weighted aggregation and the order that affects rounding.
- [ ] **Pytest** Compare reported losses and checkpoint selection.

### Stage 2. Keep loss reductions on the device

- [ ] **Pytest** Pin MUSTARD reconstruction values and gradients for mixed, all-clean, and all-anomalous masks.
- [ ] **PyTorch** Replace the shared reconstruction branch with a fixed-shape masked reduction.
- [ ] **Profiler** Measure O1/O2 dynamic gathers and stage initialization.
- [ ] **PyTorch** Change a variant-specific gather only when its trace justifies the change and the empty-group behavior can be preserved.
- [ ] **Pytest** Compare O1 unavailable-term counts, O2 losses and gradients, and any changed memory initialization outputs.

Exit check. Fit and validation reports match.
Checkpoint selection keeps the same stage and epoch.
Loss reporting needs fewer host reads.

## Phase 4. Reduce repeated scoring and update transfers

### Stage 1. Consolidate scoring transfers

- [ ] **Pytest** Pin score records, requested uncertainty fields, and optional auxiliary outputs.
- [ ] **PyTorch** Group compatible score transfers in MUSTARD after their device calculations.
- [ ] **PyTorch** Group compatible CANDI score and reference outputs.
- [ ] **PyTorch** Group compatible RedLamp scoring outputs.
- [ ] **Pytest** Check M2N2 and both MOMENT paths at their existing scoring boundaries.
- [ ] **Pytest** Compare calibrated thresholds and pre-update scores.

### Stage 2. Reduce waits within each online window

- [ ] **Pytest** Pin MUSTARD signature matches, known-anomaly exclusion, update decisions, and no-update reasons.
- [ ] **PyTorch** Reuse host signatures in the MUSTARD verification cycle.
- [ ] **PyTorch** Transfer each finished verification mask as a whole.
- [ ] **Pytest** Pin M2N2 strict threshold comparison, finite input checks, normal counts, and the full-window loss denominator.
- [ ] **Python and PyTorch** Derive M2N2 host-owned decisions from its existing CPU scores where parity holds.
- [ ] **Profiler** Measure update waits in MUSTARD, CANDI, and M2N2.
- [ ] **Pytest** Check rejection of nonfinite loss before an optimizer update.

Exit check. Online output records, calibration, allowed parameter changes, and update order match.
Each online window completes its required score and update steps before the next dependent window.
Keep checkpoint cadence and durability.

## Phase 5. Verify the full change

### Stage 1. Check behavior and performance

- [ ] **Pytest** Run `.venv/bin/python -m pytest -q`.
- [ ] **Thesis CLI** Run the CPU smoke experiment with `.venv/bin/tsad run experiment --name smd_mustard_cpu_smoke --smoke`.
- [ ] **Thesis CLI** Generate matched offline parents for the optimized online runs.
- [ ] **Thesis CLI** Repeat the CUDA comparison workloads from Phase 1 under fresh run identities.
- [ ] **Pytest and CLI** Verify interruption and resume within each revision using the same scenario.
- [ ] **Profiler** Compare synchronization counts and time inside corresponding regions.
- [ ] **Python timing** Compare repeated whole-run times and their spread.
- [ ] **PyTorch CUDA metrics** Compare peak memory for each affected workload.

### Stage 2. Review and report

- [ ] **Git** Run `git diff --check`.
- [ ] **Git** Review the code diff for out-of-scope changes.
- [ ] **Markdown** Record the verified improvement or remaining wait for each method.

Exit check. The report names each changed method, its parity checks, and its measured result.
Retain expected CPU boundaries for scoring and checkpoint writes.
Flag a measured transfer bottleneck separately before changing input staging or adding loader workers.
