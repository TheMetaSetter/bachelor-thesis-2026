# CUDA experiments: findings and next work

Date: 2026-12-02

## Solved

1. The NVIDIA L4 container can run the project with CUDA. The prepared SMD `machine-1-1` files match the checksums from the earlier run.
2. A bounded MUSTARD O0 run completed with 64 windows per split and one epoch per stage. It wrote calibration, scores, metrics, and stage checkpoints.
3. Validation metric calculation was the main measured cost. For 64 windows, its median was 5.72 seconds in stage A and 4.77 seconds in stage B. At 128 windows, the medians were 10.59 and 9.68 seconds. These are host times from three runs per size.
4. The user chose the latest [upstream VUS](https://github.com/TheDatumOrg/VUS) version. The remote project now pins revision `42b0d135398d8a45234614e01ddfb7a6f71be58e` (version 0.0.7). The tested metric source is identical to the supplied vectorization commit.
5. The upstream candidate passed the selected metric tolerance on the captured fixture and boundary cases. Its median fixture time was 0.203 seconds, compared with 4.730 seconds for the pinned reference. This is not a full-run speedup. The maximum fixture difference was `2.22e-16`; exact metric equality did not hold.
6. A bounded offline run succeeded with the new version in an isolated Python overlay. The existing metric and task-local tests passed: 35 tests. The remote project environment was then synchronized to the same VUS 0.0.7 commit, and the 35 tests passed again without the VUS overlay.
7. An experiment-only DataLoader matched the existing batch generator on real train, validation, and test splits, including partial batches. It preserved order and returned fields. The tested SMD entity did not have timestamps.

```text
Prepared SMD windows
        |
        v
  Synthetic data -> MUSTARD score -> VUS metrics
                                          |
                                          v
                            Largest validation cost measured
```

## Unsolved

1. Selected network tensors differed slightly across candidate runs and across two reference runs. The largest recorded reference difference was `1.79e-7`. The cause is not established. Equal output scores do not prove equal checkpoints.
2. One bounded run per DataLoader setting took 9.296 seconds with 0 workers, 10.794 seconds with 1 worker, and 11.803 seconds with 4 workers. The original generator took 9.404 seconds. One run per setting cannot establish a stable ranking. Exact selected-network parity failed for all three settings.
3. One pinned transfer was faster than one existing transfer, but the pinned timer excluded pinning and had no warm-up. The values matched. The measurement does not prove end-to-end benefit or copy/compute overlap.
4. One default and one deterministic-cuDNN run had equal scores, metrics, and thresholds but different selected-network tensors. Their times were 9.426 and 9.418 seconds. One run per setting does not establish repeatability or a speed difference.
5. The remote workspace is not a persistent volume. The remote code change and artifacts can be lost if the instance is recycled or destroyed.

```text
DataLoader trial -> same batch fields and score outputs
                 -> selected tensors differ slightly
                 -> more tests required before adoption
```

## Next experiments

1. Keep the VUS pin and synchronize dependencies when the project is installed in a new environment.
2. Repeat worker settings on the target workload. Measure worker memory and throughput, and test timestamps and interruption/resume. Include 8 and 16 workers only when the container limits permit them.
3. Measure pinned transfer end to end, including pinning cost. Use a timeline to check copy/compute overlap.
4. Repeat default and deterministic runs. Test strict deterministic algorithms and actual interruption/resume before claiming reproducibility.
5. Run the full experiment and full test suite only after the bounded checks and recovery gates pass. Preserve essential checkpoints, manifests, and results outside the nonpersistent container.

The [execution record](next-cuda-experiments-execution.md) contains the commands, checksums, trial results, decisions, and limits.
