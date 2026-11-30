# Reduce CUDA waits across thesis methods

Reduce avoidable waits in the training, scoring, and update code under `src/`.
Keep method outputs and the experiment protocol stable.

## Scope

- Profile all methods that run on CUDA and cover the CPU methods in regression checks.
- Start with MUSTARD and RedLamp augmentation, then address shared training statistics and remaining method-specific waits.
- Preserve score definitions, thresholds, update order, seeded augmentation, result records, and checkpoint and resume rules.
- Keep dependency versions, CUDA precision, CLI configuration, and data-loader process count at their current settings for the comparison.

## Proposed decisions

**Measure before changing optional paths.** Compare runs with the same data, seed, profiles, PyTorch version, and CUDA host.
Measure the CPU loader, transfers, augmentation, training, scoring, updates, and checkpoints in separate regions.
Keep each change if it reduces the targeted waits without a reproducible speed or memory regression.

**Keep the current numeric and random behavior.** Keep CPU random draws in the same order, with the same generator state after augmentation.
For epoch metrics, defer scalar reads and replay the current Python accumulation order when exact rounding affects monitoring or checkpoint selection.
Compare tensors with tolerances set from same-build repeat runs. Compare discrete decisions, masks, counts, and record shapes exactly.
If a change cannot preserve the agreed behavior, record the conflict before changing that path.

**Keep required CPU boundaries.** Preserve the NumPy score records that drive calibration and online decisions.
Reduce repeated transfers inside the same score or verification cycle.
Keep the online score → record → update sequence and the existing per-run resume checks.
M2N2 scoring also updates its trend, so keep calibration replay in order.
Use new run identities and revision-matched offline parents for each CUDA comparison.
The [execution identity](../../../../src/artifacts.py#L511) hashes all source Python files and dependency versions.

**Keep the project structure.** Use the current method owners and their helpers.
Add a small shared function only when it preserves the same contract for several methods.
Prefer separate, reversible changes for augmentation, epoch statistics, and scoring.

## Execution overview

- [ ] Establish a baseline on the CUDA host with isolated outputs and providers disabled.
- [ ] Reduce waits in shared augmentation and verify one complete MUSTARD offline run.
- [ ] Reduce waits in epoch statistics and MUSTARD loss calculations.
- [ ] Reduce duplicate transfers in offline scoring and online verification and updates.
- [ ] Compare results, runtime, and peak memory with the baseline.
- [ ] Review the final diff and record the measured outcome for each method.

See the [source audit](../research/research-cuda-waits.md) and the [approved phase structure](../structure/structure-cuda-waits.md).
Use the [detailed checklist](../detail/detail-cuda-waits.md) for execution.

## Open questions

The user approved the phase order.
The local machine has no CUDA device.
Phase 1 can start with local preparation after execution is requested.
CUDA measurements require the remote host.
The existing protocol determines which results and decisions the implementation must preserve.
