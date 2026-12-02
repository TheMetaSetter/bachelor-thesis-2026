# Next CUDA experiments: new container record

Date: 2026-12-02, Asia/Ho_Chi_Minh

## Scope

This is a fresh record for the container reached through SSH port `40042`. The resource values are a snapshot. They can change with container load or allocation.

At the initial inspection, no experiment had run on this container as part of this record. Later trials are recorded below. The [2026-12-01 execution record](../../2026-12-01/research/next-cuda-experiments-execution.md) contains results from the earlier container. Those results are historical and are not measurements of this container.

You will only work within `/workspace/bachelor-thesis-2026/`.

## Container resources

| Resource              | Container observation                                                                                                                                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| GPU                   | One NVIDIA L4. `nvidia-smi` reported no active compute process and 0% utilization.                                                                                                                                                                                                       |
| Tensor cores          | 232 fourth-generation Tensor Cores for an L4, according to the [NVIDIA architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=39). This is a model specification, not a direct count from the container. |
| GPU memory            | `nvidia-smi` reported 23,034 MiB total and 22,566 MiB free at inspection. The model has 24 GB nominal memory.                                                                                                                                                                            |
| CPU model             | Intel Xeon CPU at 2.20 GHz, as reported inside the container. No more specific model was reported.                                                                                                                                                                                         |
| CPU access            | Eight logical CPUs in the effective CPU set, IDs 0–7. The visible topology reports four cores with two threads per core; this is the container-visible topology.                                                                                                                          |
| CPU quota             | `cpu.max` is `768000 100000`: at most 7.68 CPU equivalents on average per quota period. This is not 7.68 physical cores.                                                                                                                                                               |
| RAM limit             | `memory.max` is 32,304,529,408 bytes, approximately 30.09 GiB. `memory.current` was 8,415,883,264 bytes, approximately 7.84 GiB, at the first sample. This includes reclaimable cache; it is not a measure of available RAM.                                                           |
| Swap limit            | `memory.swap.max` is 0 bytes.                                                                                                                                                                                                                                                            |
| Workspace storage     | The `/workspace` overlay reported approximately 32 GiB total and 23.98 GiB available at inspection.                                                                                                                                                                                      |
| Shared memory         | `/dev/shm` reported 15 GiB capacity and no usage at inspection. Its capacity does not override the container RAM limit.                                                                                                                                                                  |
| Workspace persistence | `vast-capabilities` reported `workspace_is_volume: false`. The instance guide says container storage is lost if this instance is recycled or destroyed.                                                                                                                                |

The CPU limits come from `nproc`, `Cpus_allowed_list`, `cpuset.cpus.effective`, and `cpu.max`. The RAM limits come from cgroup files. The storage values come from `df` on `/workspace` and `/dev/shm`. The GPU values come from `nvidia-smi`. No host-wide CPU or RAM total is used as the container allocation.

## Checkout and dependencies

1. Checkout: `/workspace/bachelor-thesis-2026`, branch `simplifying`, commit `577c4f5b41335150b4eb63de202e688d400834dc`. The tracked and untracked status was clean at inspection.
2. At initial inspection, Python was 3.12.16. PyTorch: 2.9.1+cu128. PyTorch reports CUDA runtime 12.8, cuDNN 91002, one visible GPU, and `torch.cuda.is_available() == True`. NumPy: 2.4.4. VUS: 0.0.6. NVIDIA driver: 595.91.07.
3. The project Python did not have `pytest` at inspection. No package was installed for this record.
4. At the earlier inspection, no prepared SMD manifest was found in `data/preprocessed/smd`. It has since appeared. The later checksum verification is in the trial ledger.
5. The earlier task directory `/workspace/cuda-next-experiments.YbxtDm` and the earlier research directory were not present at their old paths. Do not assume that their scripts, fixtures, checkpoints, or results are available here.

## Experiment state

1. The bounded baseline and 64-window validation timing have run on this container. The VUS candidates and the shortened DataLoader, pinned-transfer, and deterministic-cuDNN checks also completed here. Repetitions and recovery checks remain deferred.
2. The [detailed experiment plan](../../2026-12-01/detail/detail-next-cuda-experiments.md) remains the reference for the experiment sequence and acceptance checks. Before a new run, verify the checkout, restore or prepare the required SMD data, verify its manifest and checksums, establish the test environment, and complete one bounded flow.
3. The earlier plan stopped at Phase 4 because the requested train and validation schedules for seeds 6, 7, and 8 were not six distinct index sequences when training shuffle was disabled. The user has not selected a resolution. Do not treat this issue as resolved on the new container.
4. The user supplied an [upstream vectorized VUS candidate](https://github.com/thedatumorg/VUS/commit/97d0c368b02682735db1cb08202c2f6c50f52ec3). It has not been tested here. Compare it with the pinned reference on identical inputs, including boundary cases, before considering a change.
5. Use unique run IDs and isolated outputs. Keep credentials out of artifacts. Record each command, configuration, data identity, revision, exit status, timings, parity result, and checkpoint path. Disable external logging and upload for comparisons as specified in the plan.

## Trial ledger

The baseline and validation timing trials are recorded below. The 128-window trials completed.

1. Phase 0, stage 0.1, step 1: SSH connection succeeded with host-key verification.
2. Phase 0, stage 0.1, step 2: Read `/etc/vast-agents-guide.md`. The instance is a container; workspace persistence must be checked.
3. Phase 0, stage 0.1, step 3: `/workspace/bachelor-thesis-2026`, branch `simplifying`, commit `577c4f5b41335150b4eb63de202e688d400834dc`; Git status is clean.
4. Phase 0, stage 0.1, step 4: No tracked changes or non-ignored untracked paths were reported.
5. Phase 0, stage 0.1, step 5: Created `/workspace/cuda-next-20261202.owos82`.
6. Phase 0, stage 0.1, step 6: The tracked and non-ignored untracked change inventory is empty. There are no such changes to copy. No existing files were overwritten.
7. Phase 0, stage 0.1, step 7: NVIDIA L4, driver 595.91.07; total 23034 MiB, used 0 MiB, free 22566 MiB, utilization 0%; no compute process IDs reported.
8. Phase 0, stage 0.1, step 8: CPU set `0-7`; quota `768000 100000`, equivalent to 7.68 CPU time units.
9. Phase 0, stage 0.1, step 9: Memory limit 32304529408 bytes; current use 9528586240 bytes; swap limit 0.
10. Phase 0, stage 0.1, step 10: `/workspace` has 32 GiB total and 24 GiB available; `/dev/shm` has 15 GiB available.
11. Phase 0, stage 0.1, step 11: Process IDs and executable names: `1 bash`, `310 bash`, `316 bash`, `317 tee`, `319 boot_default.sh`, `321 sshd`, `331 ssh`, `432 jupyter-noteboo`, `555 supervisord`, `599 caddy.sh`, `600 cron.sh`, `601 instance_portal`, `607 python3`, `608 python3`, `609 syncthing.sh`, `610 cron`, `611 python3`, `613 tensorboard.sh`, `618 tunnel_manager.`, `629 python3`, `631 python3`, `637 python3`, `658 tclsh8.6`, `668 tclsh8.6`, `673 tclsh8.6`, `675 fastapi`, `676 fastapi`, `677 tensorboard`, `702 syncthing`, `713 syncthing`, `742 server`, `821 cloudflared`, `850 caddy`, `883 cloudflared`, `894 cloudflared`, `905 cloudflared`, `925 bash`, `1781 sshd`, `1791 ps`. This is a point-in-time snapshot.
12. Phase 0, stage 0.1, step 12: Project `.venv/bin/python`: Python 3.12.16, PyTorch 2.9.1+cu128, CUDA runtime 12.8, cuDNN 91002, NumPy 2.4.4, VUS 0.0.6; pytest absent. Initial `python` was not on the non-interactive PATH; `/venv/main/bin/python` lacked PyTorch.
13. Phase 0, stage 0.1, step 13: Project PyTorch reports `torch.cuda.is_available() == True`.
14. Phase 0, stage 0.1, step 14: `workspace_is_volume` is false; container files are lost on recycle or destroy.
15. Phase 0, stage 0.1, step 15: The resource, checkout, dependency, and persistence observations agree with the earlier snapshot. Memory use is now 9,528,586,240 bytes, up from 8,415,883,264 bytes. This is a point-in-time cgroup value, not free memory.
16. Phase 0, stage 0.2, step 1: Found a new SMD manifest at `/workspace/bachelor-thesis-2026/data/preprocessed/smd/63dbcbb69a34a7ee3c0d82669f28461421c023b3427c23fbb7d9389b577d95f8/manifest.json`. Its required identity and entity are not yet verified. The earlier snapshot did not contain it.
17. Phase 0, stage 0.2, step 2: No source for missing inputs is required at this point: a manifest for the earlier version exists and lists `machine-1-1`. The earlier execution record supplies the expected SHA-256 values. Verify all required files in step 4.
18. Phase 0, stage 0.2, step 3: The entity directory already contains train, validation, test, and scaler files. No restoration or overwrite was needed.
19. Phase 0, stage 0.2, step 4: The manifest and all four `machine-1-1` files have SHA-256 values identical to the earlier record.
20. Phase 0, stage 0.2, step 5: SMD version `63dbcbb69a34a7ee3c0d82669f28461421c023b3427c23fbb7d9389b577d95f8`; SHA-256: manifest `39b4f720b938dce53c9c5d4348ac0b13f31e8dbf9b57a4dc59eb9dfc50244ce5`, train `79e491b0ec676ba48b850398b68405b8178a87580530a1ccb12f0648d450d01b`, validation `60655502753782af9c81b0ddcba373ffbc334b2b2fa3ca4dc26a76ac254c2343`, test `d11e71597d077f1fb72231e9b79230037943830d776511fbfcd8cd20e6f697c4`, scaler `fb6457f73403b71578566dc541140e8f59f125eeb7ba1edf1977115eadebd8ac`.
21. Phase 0, stage 0.2, step 6: Installed pytest 9.2.0 and its dependencies into the task-local `pytest-site` directory with `uv pip install --target`. The shared project environment was not modified.
22. Phase 0, stage 0.2, step 7: With `PYTHONPATH` set to the isolated target, project Python reports `pytest 9.2.0`.
23. Phase 0, stage 0.2, step 8: `pyproject.toml` and installed VUS metadata both identify revision `467bace0c103f5c2bdb4900306d82939bcac8ff9`. Installed license metadata states Apache-2.0.
    Scope correction after step 9: The task directory was initially created outside the checkout, contrary to this document’s scope. Moved it intact to `/workspace/bachelor-thesis-2026/.cuda-next-20261202.owos82`. No pre-existing files were changed. Future task files stay inside the checkout.
24. Phase 0, stage 0.2, step 9: Comparison target: MUSTARD O0 offline, SMD `machine-1-1`, seed 6, CUDA. Data profile uses window 20, batch 256, train stride 1, validation and test stride 20, and `shuffle_train: false`. Synthetic profile `redlamp_legacy` uses segment fractions 0.2 to 0.3, spike scale 3.0, and visibility boost 1.5. Evaluation profile `mustard_latent_q95_ewma075` uses latent scores, threshold quantile 0.95, 200 VUS thresholds and maximum buffer 20. The stock experiment specifies other entities, so the task-local case must select `machine-1-1`.
25. Phase 0, stage 0.2, step 10: Created `.cuda-next-20261202.owos82/comparison.yaml` with one O0 `machine-1-1` cell, `wandb_logging: false`, and `kaggle_backup: false`.
26. Phase 0, stage 0.2, step 11: Require exact equality for indices, masks, labels, ordering, decisions, and checkpoint selection.
27. Phase 0, stage 0.2, step 12: Require exact numerical equality initially for same-input model values.
28. Phase 0, stage 0.2, step 13: Use absolute `1e-10` and relative `1e-8` VUS tolerances; report exact equality separately.
29. Phase 0, stage 0.2, step 14: Do not change tolerances after seeing results without a documented decision.
30. Phase 0, stage 0.2, step 15: Each trial must have a unique run ID and artifact path under `.cuda-next-20261202.owos82/`.
31. Phase 0, stage 0.2, step 16: Retain initial and selected checkpoints and their manifests for each applicable run.
32. Phase 1, stage 1.1, step 1: Set the three window limits to 64 in the task-local configuration.
33. Phase 1, stage 1.1, step 2: Created a task-local method profile with one epoch for stage A and one epoch for stage B. The runner must apply this profile or the equivalent built-in smoke override.
34. Phase 1, stage 1.1, step 3: The bounded offline runner completed with exit status 0 and returned `successful`. It reported train, validation, and test results and a calibration artifact.
35. Phase 1, stage 1.1, step 4: `baseline/state/run.json` records `successful` for `cuda-next-baseline-20261202-01`.
36. Phase 1, stage 1.1, step 5: The manifest identifies existing initial and best checkpoint files for both stage A and stage B under `baseline/state/`.
37. Phase 1, stage 1.1, step 6: Run ID `cuda-next-baseline-20261202-01`; command `PYTHONPATH=. .venv/bin/python .cuda-next-20261202.owos82/bounded_run.py`; revision `577c4f5b41335150b4eb63de202e688d400834dc`; one epoch per stage and 64 windows per split; exit 0. The log, settings, manifest, calibration, split results, and checkpoints are under `/workspace/bachelor-thesis-2026/.cuda-next-20261202.owos82/`.
38. Phase 1, stage 1.2, step 1: The earlier timing scripts `validation_timing.py`, `validation_metrics.py`, and `profile_validation*.py` were not found in this checkout.
39. Phase 1, stage 1.2, step 2: Prepared `validation_timing.py` in the task directory. It accepts a unique run ID, validation limit, and profile option. The output directory is derived from the run ID.
40. Phase 1, stage 1.2, step 3: Added a host timer around validation batch construction. No CUDA synchronization was added.
41. Phase 1, stage 1.2, step 4: Added a host timer around synthetic augmentation with no added CUDA synchronization.
42. Phase 1, stage 1.2, step 5: Added a host timer around `Mustard.score`, including its existing transfers. No synchronization was added; asynchronous time can appear in later operations.
43. Phase 1, stage 1.2, step 6: Added a host timer for threshold calculation after the lazy score iterator is consumed. This excludes batch scoring time from that timer.
44. Phase 1, stage 1.2, step 7: Added a host timer around validation `compute_metrics`.
45. Phase 1, stage 1.2, step 8: Added a timer around `offline.aggregate_points`. Its time includes consumption of any lazy input iterator, so it is an inclusive offline-path measurement.
46. Phase 1, stage 1.2, step 9: Three unprofiled 64-window trials `cuda-next-64-20261202-{1,2,3}` exited 0. Their logs, timing JSON files, and full run artifacts are in the task directory.
47. Phase 1, stage 1.2, step 10: Three 64-window trials, seconds per trial; median and range follow. Host timers add no explicit CUDA synchronization.

| Stage and category   | Trials                       | Median   | Range              |
| -------------------- | ---------------------------- | -------- | ------------------ |
| A total              | 5.899272, 5.683566, 5.991524 | 5.899272 | 5.683566–5.991524 |
| A windows            | 0.000878, 0.000897, 0.000804 | 0.000878 | 0.000804–0.000897 |
| A synthetic          | 0.134620, 0.132746, 0.158563 | 0.134620 | 0.132746–0.158563 |
| A score and transfer | 0.042363, 0.042161, 0.042224 | 0.042224 | 0.042161–0.042363 |
| A threshold          | 0.000387, 0.000446, 0.000284 | 0.000387 | 0.000284–0.000446 |
| A metrics            | 5.719763, 5.506051, 5.788515 | 5.719763 | 5.506051–5.788515 |
| B total              | 4.978439, 4.826210, 5.230459 | 4.978439 | 4.826210–5.230459 |
| B windows            | 0.001017, 0.000958, 0.001151 | 0.001017 | 0.000958–0.001151 |
| B synthetic          | 0.131183, 0.131737, 0.140369 | 0.131737 | 0.131183–0.140369 |
| B score and transfer | 0.073531, 0.074963, 0.080949 | 0.074963 | 0.073531–0.080949 |
| B threshold          | 0.000235, 0.000207, 0.000218 | 0.000218 | 0.000207–0.000235 |
| B metrics            | 4.771103, 4.617058, 5.006312 | 4.771103 | 4.617058–5.006312 |

43. Phase 1, stage 1.2, step 11: Profiled validation metric calculation in `cuda-next-profile64-20261202-1`; exit 0. The `.prof` file and run artifacts are in the task directory.
44. Phase 1, stage 1.2, step 12: Across both stages, `compute_metrics` had 2 calls and 15.026559 seconds cumulative; `RangeAUC_volume_opt` had 116 calls and 13.773932 seconds cumulative. These include profiling overhead.
45. Phase 1, stage 1.2, step 13: Increased only `max_validation_windows` to 128 in the task-local comparison configuration; train and test limits remain 64.
46. Phase 1, stage 1.2, step 14: Three unprofiled 128-window trials `cuda-next-128-20261202-{1,2,3}` exited 0. Their logs, timing JSON files, and full run artifacts are in the task directory.
47. Phase 1, stage 1.2, step 15: Profiled validation metric calculation in `cuda-next-profile128-20261202-1`; exit 0. The profile and run artifacts are in the task directory.
48. Phase 1, stage 1.2, step 16: Each stage processed 64 or 128 synthetic segments, respectively, as confirmed by 128 or 256 total `_range_metrics` calls across both stages. Each window had 20 points. Both settings used 200 VUS thresholds and maximum buffer 20. For 128 windows, stage A total was 10.912671 s median (10.826221–11.089231); stage B total was 10.040834 s median (9.824536–10.336902). The corresponding metric medians were 10.588769 s and 9.676447 s. The 64-window values are in step 10. The 128-window profile recorded 234 VUS calls and 27.153274 s cumulative in VUS; the two metric calls took 28.459639 s cumulative.
49. Phase 1, stage 1.2, step 17: Profiled metric times for stage A/B were 8.142510/6.884153 s at 64 windows and 14.819657/13.640022 s at 128. Against the respective unprofiled medians, differences were +2.422747/+2.113050 s and +4.230888/+3.963575 s. These are separate runs and estimate profiler overhead; they are not paired overhead measurements.
50. Phase 1, stage 1.2, step 18: Inclusive offline `aggregate_points` times across the three runs were 0.080113, 0.075696, and 0.074667 s at 64 windows; median 0.075696 s. At 128 windows they were 0.087965, 0.080936, and 0.080404 s; median 0.080936 s. These include lazy input work and are not isolated aggregation-only costs.
51. Phase 2, stage 2.1, step 1: Read the pinned `RangeAUC_volume_opt` and `src/evaluation_metrics.py` caller. The implementation repeats threshold work inside each buffer size; the caller uses the returned mean VUS ROC and PR for eligible segments.
52. Phase 2, stage 2.1, step 2: The installed `RangeAUC_volume_opt_mem` caches threshold predictions in a floating-point matrix and reuses them for each buffer size. It uses more memory and may change floating-point behavior.
53. Phase 2, stage 2.1, step 3: The earlier record describes caching repeated threshold calculations within each buffer size while retaining all 200 outputs. The earlier candidate source is not present at its old location on this container. Its previous fixture results do not prove parity on new inputs.
54. Phase 2, stage 2.1, step 4: Fetched the public VUS repository into the task directory and inspected commit `97d0c368b02682735db1cb08202c2f6c50f52ec3`. It vectorizes `sequencing` and threshold calculations with NumPy, sorting, prefix sums, and array operations. The buffer-size loop remains. This inspection does not prove metric parity or GPU execution.
55. Phase 2, stage 2.1, step 5: The memory candidate is included in the pinned VUS dependency. The repeated-threshold candidate is a proposed task-local change based on that implementation. The vectorized candidate comes from upstream commit `97d0c368`. Both pinned and upstream `setup.py` metadata declare Apache-2.0; no root `LICENSE` file was found at the upstream commit. The upstream module imports NumPy, pandas, tqdm, and scikit-learn. Caching trades memory for less repeated work; vectorization can change floating-point operation order and edge-case behavior.
56. Phase 2, stage 2.1, step 6: All three candidates accept the same labels, scores, threshold count, and buffer size. The memory and repeated-threshold approaches intend to retain the pinned definition. The vectorized implementation intends the same definition, but parity and edge cases remain unverified.
57. Phase 2, stage 2.1, step 7: Captured the first stage-A synthetic validation scores, labels, and segment boundaries from bounded run `cuda-next-fixture-20261202-1`, exit 0. Fixture `.cuda-next-20261202.owos82/vus-fixture.npz` SHA-256 is `324d0f0a537e161b9142167c6c39d86691dab5de04da34fd54ba7231d2db6e55`. The run used the same 64-window, seed 6 configuration and pinned code recorded above.
58. Phase 2, stage 2.1, step 8: Added task-local API cases for mixed, all-normal, all-anomaly, and empty labels. They are not yet executed.
59. Phase 2, stage 2.1, step 9: Added task-local API cases for tied scores, nearby anomaly ranges with overlapping buffers, and anomalies at both boundaries. They are not yet executed.
60. Phase 2, stage 2.2, step 1: Prepared `vus_memory.py`, a task-local adapter for the installed `RangeAUC_volume_opt_mem`.
61. Phase 2, stage 2.2, step 2: Memory-candidate parity and API tests passed: 15 tests in 11.32 s. Per-segment and aggregate outputs were compared against the pinned implementation. Details are in `memory-parity.log`.
62. Phase 2, stage 2.2, step 3: All tested memory-candidate values matched exactly. The bounded fixture had 118 defined values and 12 undefined values; maximum absolute and relative differences were zero. The other cases also matched, including undefined normal, anomaly, and empty cases.
63. Phase 2, stage 2.2, step 4: On the same fixture, reference times were 4.839, 4.693, 4.769 s; memory-candidate times were 4.247, 4.139, 4.429 s. Medians were 4.769 s and 4.247 s. Each timing used a separate process.
64. Phase 2, stage 2.2, step 5: Process peak resident memory was 175832–176004 KiB for reference and 175608–176016 KiB for the memory candidate. This includes Python and dependencies; the small fixture does not establish memory scaling.
65. Phase 2, stage 2.2, step 6: The bounded memory-candidate run `cuda-next-memory-20261202-1` exited 0. Its outputs are in the task directory.
66. Phase 2, stage 2.2, step 7: Stage monitors, split metrics, segment records, point-score tables, and calibration threshold matched the bounded reference exactly. Each stage had one candidate epoch. The stage-A initial network matched; stage-A best, stage-B initial, and stage-B best networks differed in `encoder.network.1.weight` by up to `5.2154064e-8`. Exact checkpoint parity failed. Equal score tables and threshold imply equal threshold decisions. This comparison does not establish the cause of the parameter difference.
67. Phase 2, stage 2.2, step 8: The memory candidate passed fixture metric parity and reduced fixture median time, but failed exact selected-network parity in the bounded run. Do not change the production default on this evidence.
68. Phase 2, stage 2.2, step 9: Prepared task-local `vus_dedup.py` from the pinned method. It caches repeated threshold results within each buffer size and keeps the original output positions. It is an experimental adaptation, not a production change.
69. Phase 2, stage 2.2, step 10: Repeated-threshold candidate parity and API tests passed: 15 tests in 7.65 s. Per-segment and aggregate outputs were compared against the pinned implementation.
70. Phase 2, stage 2.2, step 11: All tested repeated-threshold values matched exactly. The fixture had 118 defined and 12 undefined values; maximum absolute and relative differences were zero. The boundary and undefined cases matched.
71. Phase 2, stage 2.2, step 12: On the same fixture, reference times were 4.757, 4.839, 4.765 s; repeated-threshold times were 0.857, 0.906, 0.870 s. Medians were 4.765 s and 0.870 s. Each timing used a separate process.
72. Phase 2, stage 2.2, step 13: Process peak resident memory was 175828–176316 KiB for reference and 176076–176876 KiB for the repeated-threshold candidate. These include Python and dependencies and do not establish memory scaling.
73. Phase 2, stage 2.2, step 14: Bounded repeated-threshold run `cuda-next-dedup-20261202-1` exited 0.
74. Phase 2, stage 2.2, step 15: Stage monitors, split metrics, segment records, point-score tables, and calibration threshold matched exactly. The initial stage-A network matched, but later networks differed in `encoder.network.1.weight` by up to `1.1920929e-7`. Exact checkpoint parity failed. Identical point scores and threshold imply identical threshold decisions. The cause of the parameter difference is not established.
75. Phase 2, stage 2.2, step 16: The repeated-threshold candidate passed fixture metric parity and reduced fixture median time, but failed exact selected-network parity in the bounded run. Do not change the production default on this evidence.
76. Phase 2, stage 2.2, step 17: Prepared the upstream commit’s `metrics.py` and a task-local adapter. The adapter uses the upstream class, including its vectorized `sequencing` method. The installed package is unchanged.
77. Phase 2, stage 2.2, step 18: Vectorized-candidate tolerance parity and API tests passed: 15 tests in 6.79 s. Per-segment and aggregate results were compared against the pinned implementation.
78. Phase 2, stage 2.2, step 19: The fixture had 118 defined and 12 undefined values. The vectorized values were within the pre-set tolerance, but not exactly equal: maximum absolute difference `2.220446049250313e-16`, maximum relative difference `2.4550214857078136e-16`. The tested boundary and undefined cases matched exactly.

User decision: Use the latest version of [TheDatumOrg/VUS](https://github.com/TheDatumOrg/VUS) for VUS calculations. Add Stage 2.4, implement it promptly, and continue to Phase 3. At inspection, upstream `main` was `42b0d135398d8a45234614e01ddfb7a6f71be58e`, version 0.0.7. Its `vus/utils/metrics.py` is identical to the tested commit `97d0c368b02682735db1cb08202c2f6c50f52ec3`; only `setup.py` changed between these revisions. Pin the chosen revision for reproducibility. This supersedes the earlier restriction against changing the default; measured differences and failed gates remain documented.

79. Phase 2, stage 2.2, step 20: On the same fixture, reference times were 4.582, 4.730, 4.791 s; vectorized times were 0.203, 0.214, 0.201 s. Medians were 4.730 s and 0.203 s. These are isolated fixture timings, not full-run speedups.
80. Phase 2, stage 2.2, step 21: Process peak resident memory was 175848–176300 KiB for reference and 175872–176272 KiB for the vectorized candidate. This includes Python and dependencies and does not establish memory scaling.
81. Phase 2, stage 2.2, step 22: Bounded upstream-vectorized run `cuda-next-vector-20261202-1` exited 0.
82. Phase 2, stage 2.2, step 23: Split metrics, segment records, point-score tables, threshold, and stage-B monitor matched the bounded reference. Stage-A synthetic VUS PR and ROC differed by approximately `1.11e-16`. The initial stage-A network matched; later networks differed in `encoder.network.1.weight` by up to `7.4505806e-8`. Exact checkpoint parity failed. Equal scores and threshold imply equal threshold decisions. No cause for the checkpoint difference is established.
83. Phase 2, stage 2.2, step 24: The upstream candidate passed metric tolerance and ran the bounded flow. Its fixture median was 0.203 s versus 4.730 s reference. It did not meet exact VUS or selected-network equality. The user chose the latest upstream revision despite these recorded differences.
84. Phase 2, stage 2.3, step 1: The baseline and first repeated reference run had identical stage monitors, metrics, score tables, and threshold. Stage-A initial networks matched; stage-A best and both later networks differed in `encoder.network.1.weight` by up to `1.7881393e-7`.
85. Phase 2, stage 2.3, step 2: Reference-versus-reference variation shows that checkpoint differences are not unique to a VUS candidate. The measurements do not establish why the network tensors differ.
86. Phase 2, stage 2.3, step 3: Candidate comparison on one captured fixture:

```text
Pinned reference       4.730–4.769 s median   reference
Memory cache           4.247 s median         exact metric parity
Repeated thresholds    0.870 s median         exact metric parity
Upstream vectorized    0.203 s median         within tolerance; not exact
```

The user selected the latest upstream version. Fixture timings are not full-run speedups. All bounded candidates had selected-network differences; reference repeats also differed.

87. Phase 2, stage 2.3, step 4: Exact selected-network equality failed for all candidate runs and reference repeats. Exact VUS equality also failed for the upstream fixture, although it passed the defined tolerance. The user selected upstream commit `42b0d135398d8a45234614e01ddfb7a6f71be58e`.

88. Phase 2, stage 2.3, step 5: The comparison and user decision are recorded above and in the study note. Implementation follows in Stage 2.4.

89. Phase 2, stage 2.4, step 1: Upstream default branch resolved to `42b0d135398d8a45234614e01ddfb7a6f71be58e`, version 0.0.7. Git diff confirmed its metric module is identical to the tested `97d0c368` commit. The only intervening change is in `setup.py`.

90. Phase 2, stage 2.4, step 2: Updated the remote checkout `pyproject.toml` VUS pin from `467bace0` to `42b0d135398d8a45234614e01ddfb7a6f71be58e`.

91. Phase 2, stage 2.4, step 3: Installed VUS 0.0.7 from revision `42b0d135398d8a45234614e01ddfb7a6f71be58e` into isolated `vus-latest-site` with `uv pip install --target --no-deps`. The project environment remains unchanged.

92. Phase 2, stage 2.4, step 4: The installed `metrics.py` is byte-identical to the tested upstream candidate. With the isolated VUS 0.0.7 on `PYTHONPATH`, 15 API and installed-versus-candidate tests passed in 1.76 s. The earlier old-versus-new tolerance comparison remains the parity evidence; this test also checks installation identity.

93. Phase 2, stage 2.4, step 5: Bounded offline run `cuda-next-latest-20261202-1` completed with exit 0 using VUS 0.0.7 from the isolated target. Its outputs are in the task directory.

94. Phase 2, stage 2.4, step 6: Reviewed the one-line dependency pin change; `git diff --check` passed. The bounded run manifest records successful status and VUS 0.0.7. The installed upstream metric passed the specified tolerance but is not bitwise equal to the old reference on the fixture. At this step, the shared project Python still had VUS 0.0.6; the verified run used the isolated overlay. The later environment synchronization is recorded below.

95. Stage 3, step 1: `src.prepared_data.iter_batches` builds batches from `_window_schedule`, retaining `x`, `indices`, `segment_ids`, `identity`, and optional labels and timestamps. Offline scoring, method runtime, and MUSTARD use imported copies of this generator.

96. Stage 3, step 2: Prepared the experiment-only `loader_adapter.py`. It uses the existing window schedule, ordered batches, a separate seeded DataLoader generator, and retains metadata. Each dataset item is one complete CPU/NumPy batch.

97. Stage 3, step 3: Zero-worker parity passed on the real train, validation, and test splits: 3 tests, including batches of 17, 17, and 6 windows. All returned fields, values, indices, order, and identity matched. This SMD entity has no timestamp field, so timestamps were not exercised.

98. Stage 3, step 4, first attempt: `cuda-loader-base-20261202-1` exited 127 because `/usr/bin/time` is not available in the container. No experiment was started. Retry with a new run ID and a Python wall-clock wrapper.

99. Stage 3, step 4: Baseline `cuda-loader-base-20261202-2` exited 0 in 9.404 s, including Python startup. Child peak RSS was 2,014,920 KiB. It used the existing generator and isolated VUS 0.0.7.

100. Stage 3, step 5: The 0-, 1-, and 4-worker bounded trials each exited 0. Elapsed times including startup were 9.296, 10.794, and 11.803 s; peak child RSS values were 1,997,452, 1,990,912, and 2,010,628 KiB. Peak child RSS is not the total memory of all workers. The user installed `time` after the earlier failed attempt; the Python timer was retained for consistency.

101. Stage 3, step 6: All worker settings matched the baseline stage monitors, split metrics, segment records, point-score tables, and calibration threshold exactly. The stage-A initial networks matched. The selected networks differed by up to `2.9802322e-8`, `1.9371510e-7`, and `1.1175871e-7` for 0, 1, and 4 workers. Exact network checkpoint parity failed; reference-versus-reference variation was also observed. Equal scores and thresholds imply equal threshold decisions.

102. Stage 3, step 7: Baseline and 0/1/4-worker wall times were 9.404/9.296/10.794/11.803 s, one trial each. The container has eight visible logical CPUs and a 7.68 CPU-equivalent quota. Exact checkpoint parity failed for each worker setting; no worker setting is approved for production by this test. Counts 8 and 16, repeated timings, timestamp coverage, total worker memory, and actual interruption/resume checks are deferred.

103. Stage 4, step 1: Compared one real `[64, 20, 38]` training batch. With synchronization at measurement boundaries, the existing conversion took 0.002069 s and the already-pinned nonblocking transfer took 0.000334 s. Pin allocation and conversion were outside the second timer. Both CUDA tensors had equal values. This is one measurement without warm-up or end-to-end timing.

104. Stage 4, step 2: The two transferred tensors were equal. The timing excludes pinning for the second method and cannot establish end-to-end benefit. No timeline was captured, so copy/compute overlap is unverified.

105. Stage 4, step 3: The default and deterministic-cuDNN bounded trials exited 0 in 9.426 s and 9.418 s, respectively, including process startup. The deterministic trial set `cudnn.deterministic=True` and `cudnn.benchmark=False`.

106. Stage 4, step 4: Default and deterministic runs had equal monitors, split metrics, segment records, point-score tables, and calibration thresholds. Their selected networks differed in `encoder.network.1.weight` by up to `1.8626451e-7`. Equal point scores and thresholds imply equal threshold decisions. Wall times were 9.426 s and 9.418 s; one trial cannot establish a speed difference.

107. Stage 4, step 5: One run per setting cannot prove repeatability. The strict deterministic-algorithms diagnostic, interrupted-resume checks, and full-run comparisons are deferred. The result does not establish that cuDNN settings caused the checkpoint differences.

108. Stage 5, step 1: Existing `tests/test_metrics.py` and task-local VUS API, candidate-identity, and DataLoader batch tests passed with the VUS 0.0.7 overlay: 35 tests in 3.96 s. This is not the full test suite.

109. Stage 5, step 2: `git diff --check` passed. Remote tracked changes consist of the VUS pin in `pyproject.toml`; the experiment directory is untracked. No unrelated tracked changes were reported.

110. Stage 5, step 3: Updated [the study note](cuda-experiments-study-notes.md) with solved problems, open problems, next experiments, and diagrams.

111. Stage 5, step 4: Preserved logs, scripts, profiles, fixtures, run manifests, outputs, and checkpoints in local `cuda-next-experiment-records.tar.gz` (47 MiB). Local and remote SHA-256 both equal `6cb5857d118ba5e0c3be110c7dc37fbb9f8635b46bc92dd43a433a0c6209ab12`. The archive excludes package installations and the upstream Git clone. The archive was briefly created under remote `/tmp`, outside the stated checkout boundary, then moved into the task directory; no pre-existing file was changed. The same VUS pin was also applied to the local checkout so the dependency decision survives container loss.

112. Stage 5, step 5: Deferred repeated worker trials, worker counts 8 and 16, timestamp coverage, total worker-memory sampling, pinned-transfer end-to-end timing and timeline, strict deterministic diagnostics, interrupted recovery, full runs, and the full suite. The remote workspace is not volume-backed. The local archive preserves current experiment artifacts, but future remote-only changes remain at risk until copied.

113. Follow-up to the user decision: Synchronized the remote project `.venv` to VUS 0.0.7 at `42b0d135398d8a45234614e01ddfb7a6f71be58e`. Package metadata confirms the commit. The 35 metric and batch tests passed again in 3.95 s without the VUS overlay. The local project pin was also updated; its Python environment was not synchronized.

## Detailed execution plan

Use this checklist for the new container. Execute each step in order. Record the result of each step before the next step. Check a box only after its action is complete. Record failed trials and their artifacts. A negative result can complete a comparison step; it is not a passing result. Stop at an unmet required gate. Do not run a later step around that gate.

Use the original production behavior as the reference. Stage 2.4 updates the VUS dependency at the user’s direction. Do not change public configuration or checkpoint formats in these experiments. Use isolated scripts and output directories. Disable W&B and Kaggle for comparison runs. Keep credentials and process command-line arguments out of logs and reports. Keep source labels out of model scoring. Preserve window identity and online causality.

### Phase 0: Establish the new container baseline

#### Stage 0.1: Verify the environment

1. [X] **Tool: SSH.** Connect to the authorized container on port `40042` with host-key verification.
2. [X] **Tool: shell.** Read `/etc/vast-agents-guide.md`.
3. [X] **Tool: Git.** Record the checkout path, branch, commit, and status.
4. [X] **Tool: Git.** Record tracked changes and untracked paths.
5. [X] **Tool: shell.** Create a unique task directory outside existing run directories.
6. [X] **Tool: shell.** Preserve existing tracked and untracked changes before experimental edits.
7. [X] **Tool: `nvidia-smi`.** Record the GPU model, driver, memory, utilization, and active GPU process IDs.
8. [X] **Tool: cgroups.** Record the effective CPU set and CPU quota.
9. [X] **Tool: cgroups.** Record the memory limit, current usage, and swap limit.
1. [X] **Tool: `df`.** Record workspace and shared-memory capacity and available space.
1. [X] **Tool: process monitor.** Record process IDs and executable names without command-line arguments.
1. [X] **Tool: Python.** Record Python, PyTorch, CUDA runtime, cuDNN, NumPy, VUS, and pytest versions or their absence.
1. [X] **Tool: PyTorch.** Verify that CUDA is available to the project Python.
1. [X] **Tool: shell.** Record whether `/workspace` is backed by a persistent volume.
1. [X] **Tool: results note.** Record the observed environment and any change from the snapshot above.

#### Stage 0.2: Establish inputs and comparison rules

1. [X] **Tool: dataset manifest.** Search for the required prepared SMD version and entity.
2. [X] **Tool: dataset provenance.** Identify a verified source for missing inputs or a reproducible preparation method.
3. [X] **Tool: shell.** Restore or prepare the required data without overwriting existing files.
4. [X] **Tool: dataset manifest.** Verify the manifest, entity files, and their checksums.
5. [X] **Tool: results note.** Record the prepared-data identity and checksums.
6. [X] **Tool: Python environment.** Provide pytest in an isolated environment without changing the shared installation.
7. [X] **Tool: pytest.** Verify that the project Python can invoke pytest in that environment.
8. [X] **Tool: Git.** Verify the exact pinned VUS revision and its license.
9. [X] **Tool: configuration.** Record the MUSTARD O0, SMD `machine-1-1`, seed 6, CUDA, evaluation, synthetic, and batch settings.
1. [X] **Tool: configuration.** Set the task-local comparison configuration to disable W&B and Kaggle.
1. [X] **Tool: results note.** Set exact equality for indices, masks, labels, ordering, decisions, and checkpoint selection.
1. [X] **Tool: results note.** Set exact numerical equality as the initial same-input model criterion.
1. [X] **Tool: results note.** Set VUS tolerances to absolute `1e-10` and relative `1e-8`, and report exact equality separately.
1. [X] **Tool: results note.** Record that tolerances must not change after observing results without a documented decision.
1. [X] **Tool: results note.** Define a unique run ID and an artifact path for each trial.
1. [X] **Tool: results note.** Require the initial and selected checkpoints and their manifests for each applicable run.

**Exit check:** The checkout, resources, test environment, CUDA, dataset, configuration, and comparison rules are recorded. If a required input or environment cannot be established, record the missing item and stop.

### Phase 1: Confirm validation cost

#### Stage 1.1: Complete one bounded flow

1. [X] **Tool: configuration.** Limit train, validation, and test to 64 windows each.
2. [X] **Tool: configuration.** Set stage A and stage B to one epoch each.
3. [X] **Tool: experiment runner.** Run one offline combination through fit, calibration, scoring, and result writing.
4. [X] **Tool: run manifest.** Verify successful status.
5. [X] **Tool: run manifest.** Verify the initial and selected checkpoints for both stages.
6. [X] **Tool: results note.** Record the run ID, command, settings, revision, exit status, and artifact paths.

#### Stage 1.2: Measure validation and aggregation

1. [X] **Tool: source inspection.** Locate the earlier timing scripts or verify that they are unavailable.
2. [X] **Tool: Python.** Prepare a task-local timing script with unique run IDs, limits, and output paths.
3. [X] **Tool: Python.** Instrument window construction without adding CUDA synchronization.
4. [X] **Tool: Python.** Instrument synthetic generation without adding CUDA synchronization.
5. [X] **Tool: Python.** Instrument model scoring and its transfers without adding CUDA synchronization.
6. [X] **Tool: Python.** Instrument threshold aggregation.
7. [X] **Tool: Python.** Instrument metric calculation.
8. [X] **Tool: Python.** Instrument `aggregate_points` in the actual offline path.
9. [X] **Tool: experiment runner.** Run three unprofiled 64-window trials.
1. [X] **Tool: results note.** Record each stage time, median, and range.
1. [X] **Tool: `cProfile`.** Profile metrics in one 64-window trial.
1. [X] **Tool: `pstats`.** Record VUS call counts and cumulative time.
1. [X] **Tool: configuration.** Increase only the validation limit to 128 windows.
1. [X] **Tool: experiment runner.** Run three unprofiled 128-window trials.
1. [X] **Tool: `cProfile`.** Profile metrics in one 128-window trial.
1. [X] **Tool: results note.** Record window counts, segment counts, thresholds, buffer size, and timing for both limits.
1. [X] **Tool: results note.** Record profiler overhead separately from unprofiled times.
1. [X] **Tool: results note.** Record the separate point-aggregation measurements.

**Exit check:** Both sizes have three successful unprofiled trials, one metric profile, and point-aggregation measurements. Otherwise record the missing evidence and stop.

### Phase 2: Compare VUS candidates

#### Stage 2.1: Prepare candidate comparisons

1. [X] **Tool: source inspection.** Read the pinned `RangeAUC_volume_opt` and its project callers.
2. [X] **Tool: source inspection.** Inspect the installed memory-caching VUS implementation.
3. [X] **Tool: source inspection.** Inspect the earlier repeated-threshold approach.
4. [X] **Tool: web and Git.** Inspect upstream vectorized commit `97d0c368b02682735db1cb08202c2f6c50f52ec3`.
5. [X] **Tool: results note.** Record the source, license, dependencies, expected benefit, and numerical risks for each candidate.
6. [X] **Tool: results note.** Record which candidates can retain the same inputs, threshold count, buffer size, and metric definition.
7. [X] **Tool: NumPy.** Save a small score-and-label fixture from a bounded run with provenance and checksum.
8. [X] **Tool: pytest.** Add API-boundary cases for mixed, all-normal, all-anomaly, and empty inputs.
9. [X] **Tool: pytest.** Add cases for tied scores, overlapping anomaly ranges, and boundaries.

#### Stage 2.2: Test each candidate

For a candidate that cannot be tested, record the specific reason. Record a conditional step as not applicable when its condition is false.

1. [X] **Tool: Python.** Prepare the memory-caching candidate in the task directory.
2. [X] **Tool: pytest.** Compare its per-segment and aggregate VUS outputs with the pinned reference.
3. [X] **Tool: results note.** Record undefined results and exact, maximum absolute, and maximum relative differences.
4. [X] **Tool: timer.** Run at least three unprofiled reference and memory-candidate measurements on identical inputs.
5. [X] **Tool: memory monitor.** Record the memory-candidate and reference memory use.
6. [X] **Tool: experiment runner.** Run bounded validation with the memory candidate if parity passes.
7. [X] **Tool: artifact comparison.** Compare its metrics, thresholds, decisions, and selected checkpoints with a matching reference run if it ran.
8. [X] **Tool: results note.** Record the memory-candidate outcome or the failed gate.
9. [X] **Tool: Python.** Prepare the repeated-threshold candidate in the task directory.
1. [X] **Tool: pytest.** Compare its per-segment and aggregate VUS outputs with the pinned reference.
1. [X] **Tool: results note.** Record undefined results and exact, maximum absolute, and maximum relative differences.
1. [X] **Tool: timer.** Run at least three unprofiled reference and repeated-threshold measurements on identical inputs.
1. [X] **Tool: memory monitor.** Record the repeated-threshold and reference memory use.
1. [X] **Tool: experiment runner.** Run bounded validation with the repeated-threshold candidate if parity passes.
1. [X] **Tool: artifact comparison.** Compare its metrics, thresholds, decisions, and selected checkpoints with a matching reference run if it ran.
1. [X] **Tool: results note.** Record the repeated-threshold outcome or the failed gate.
1. [X] **Tool: Python.** Prepare the upstream vectorized candidate in the task directory.
1. [X] **Tool: pytest.** Compare its per-segment and aggregate VUS outputs with the pinned reference.
1. [X] **Tool: results note.** Record undefined results and exact, maximum absolute, and maximum relative differences.
2. [X] **Tool: timer.** Run at least three unprofiled reference and vectorized-candidate measurements on identical inputs.
2. [X] **Tool: memory monitor.** Record the vectorized-candidate and reference memory use.
2. [X] **Tool: experiment runner.** Run bounded validation with the vectorized candidate if parity passes.
2. [X] **Tool: artifact comparison.** Compare its metrics, thresholds, decisions, and selected checkpoints with a matching reference run if it ran.
2. [X] **Tool: results note.** Record the vectorized-candidate outcome or the failed gate.

#### Stage 2.3: Decide what the evidence supports

1. [X] **Tool: results note.** Record same-configuration reference-versus-reference checkpoint variation.
2. [X] **Tool: results note.** Distinguish observed checkpoint differences from a proven cause.
3. [X] **Tool: Markdown.** Compare all candidates with a diagram and a recommendation.
4. [x] **Tool: results note.** Record all failed gates and the user’s selected upstream revision.
5. [x] **Tool: results note.** Present the comparison and the user’s decision.

#### Stage 2.4: Implement chosen candidate

1. [x] **Tool: Git.** Confirm the latest upstream revision and its metric source against the tested candidate.
2. [x] **Tool: configuration.** Pin the VUS dependency to the chosen latest upstream commit.
3. [x] **Tool: isolated Python environment.** Install the selected revision without changing shared packages.
4. [x] **Tool: pytest.** Run the metric API and upstream parity tests against the installed revision.
5. [x] **Tool: experiment runner.** Run one bounded offline flow with the selected dependency.
6. [x] **Tool: Git.** Review the dependency change and record the test results and numerical limits.

**Exit check:** Each candidate has parity and timing evidence or a specific reason it could not be tested. The chosen dependency and its checks are recorded before Phase 3.

### Phases 3–6: Shorter experiment sequence

The user requested a shorter sequence on 2026-12-02. The earlier plan required three trials for each of five worker counts, six transfer schedules, actual interruption and resume checks, and full deterministic runs. These are deferred. The shorter sequence below is exploratory. One trial per setting cannot establish a stable speed ranking. It does not establish recovery parity or full-run reproducibility.

#### Stage 3: Compare one DataLoader batch schedule

1. [x] **Tool: source inspection.** Record the current batch generator and required metadata.
2. [x] **Tool: Python.** Prepare a task-local DataLoader adapter that preserves the existing window schedule.
3. [x] **Tool: pytest.** Compare zero-worker DataLoader batches with the existing generator, including order, indices, metadata, and the final batch.
4. [x] **Tool: experiment runner.** Run one bounded baseline with the latest VUS and the existing generator.
5. [x] **Tool: DataLoader.** Run one bounded trial for each of 0, 1, and 4 workers, in order, if the batch parity test passes.
6. [x] **Tool: artifact comparison.** Compare scores, metrics, decisions, and checkpoints with the bounded baseline.
7. [x] **Tool: results note.** Record times, resource limits, parity, and the deferred worker counts and recovery checks.

**Gate:** If batch parity fails, record the failure and do not use the adapter in the next stage.

#### Stage 4: Compare transfer and deterministic settings

1. [x] **Tool: PyTorch.** Compare one existing CPU-to-GPU batch transfer with a pinned, nonblocking transfer using the same batch. Synchronize only at measurement boundaries.
2. [x] **Tool: results note.** Record transfer times, value equality, and that overlap is unverified without a timeline.
3. [x] **Tool: experiment runner.** Run one bounded default and one bounded deterministic-cuDNN trial with the latest VUS.
4. [x] **Tool: artifact comparison.** Compare scores, thresholds, decisions, checkpoints, and elapsed time.
5. [x] **Tool: results note.** Record that one trial per setting does not prove repeatability and that strict deterministic, interrupted-resume, and full-run checks are deferred.

#### Stage 5: Review and preserve

1. [x] **Tool: pytest.** Run the applicable metric and batch tests.
2. [x] **Tool: Git.** Run `git diff --check` and review the changed files.
3. [x] **Tool: Markdown.** Update the study note with solved problems, open problems, and next experiments.
4. [x] **Tool: storage.** Preserve the small essential records in the local project and record any remote-only artifacts.
5. [x] **Tool: results note.** Record deferred checks and the nonpersistent workspace risk.
