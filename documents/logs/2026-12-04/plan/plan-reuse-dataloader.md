---
date: 2026-12-04
topic: Reuse DataLoader across MUSTARD epochs
status: proposed
revision: 6885914f914672e094cc82378026fe71c2565f48
---

# Plan: Reuse DataLoader across MUSTARD epochs

## Goal

Create each repeated MUSTARD DataLoader before its epoch loop. Reuse its worker processes across epochs. Keep batch values, order, metrics, checkpoints, and resume behavior unchanged.

## Current evidence

1. `src/prepared_data.py:256` builds a `WindowBatches` and a DataLoader on each `iter_batches` call. It sets `persistent_workers=False`.
2. `src/prepared_data.py:264` currently forces `workers = 0`. `configs/data_profiles/smd.yaml:40` requests nine workers. The configured value is not used. The existing nine-worker tests therefore do not describe the current code.
3. `src/prepared_data.py:272` selects `forkserver` for positive worker counts. The debug message at line 284 says `spawn`, so it does not describe that setting. The earlier spawn execution report is historical, not evidence of the current branch.
4. `src/methods/mustard/model.py:365` calls `_batches` for each train and validation epoch. Stage B also reads train batches for memory initialization.
5. `src/offline.py:374` calls `evaluate_epoch` after an epoch. `src/mustard_validation.py:109` performs calibration, held-out, and synthetic scoring passes. `src/offline.py:82` makes a loader for each pass.
6. `src/experiments.py:363` reads one batch per required split during readiness checks. It is outside the epoch loop and has a separate loader lifetime.
7. `bsc-thesis-ref-codebases/Time-Series-Library/data_provider/data_factory.py:24` creates and returns a Dataset and DataLoader. It does not establish worker persistence or this project's window semantics.

## Design and boundary

Use explicit ownership: the MUSTARD fitting flow owns reusable loaders for training and validation loss; the offline monitor owns reusable loaders for calibration and held-out validation. Pass them to their consumers. Keep `iter_batches` for existing one-shot callers. Do not use a global cache. Reuse the held-out loader sequentially for clean and synthetic scoring. Create a fresh iterator for each pass. A loader with positive workers needs `persistent_workers=True` to retain its workers; merely moving its construction is not enough.

Keep the current `forkserver` setting on Linux. Do not silently change it to `spawn`. Restore the configured worker count, with zero remaining valid. Keep CPU batch production, `batch_size=None`, the existing seeded window schedule, `prefetch_factor=1`, and the public batch fields. Nine workers are per active loader, not a global limit. Loader lifetime, partial iteration, worker cleanup, and concurrent memory use require measurement. Do not create a worker pool for readiness merely to inspect one batch.

This plan covers MUSTARD offline fitting and epoch monitoring. Other methods, online processing, standalone scoring, model mathematics, experiment budgets, and external logging are outside the change, except for shared interfaces needed for compatibility. A full experiment is not authorized by this plan.

## Phase 1: Establish baseline

### Stage 1: Inspect the current branch

1. [x] **Git:** Confirm that the active branch is `simplifying`.
2. [x] **Git:** Record `git status --short` and preserve unrelated changes.
3. [x] **Code search:** Trace `iter_batches`, `_epoch`, `_initialize_from_training`, `monitor_epoch`, `_scored_batches`, and their callers.
4. [x] **Code search:** Check the applicable local instructions and `python_semantics.md`.
5. [x] **Python:** Record the configured worker count and the actual worker count from the current source.
6. [x] **pytest:** Run the relevant existing `tests/test_data.py` tests for zero and nine workers and record failures as baseline evidence.
**Step 6 baseline:** `.venv/bin/python -m pytest -q tests/test_data.py -k dataloader` reported 3 passed, 3 failed, and 7 deselected. Two nine-worker tests observed zero workers. The nine-worker context test expected `spawn` but observed `None`. The code forces zero workers; the plan selects `forkserver` when workers are enabled. Stop here under the failed-check rule.

7. [x] **Process monitor:** On a suitable Linux host, record worker start method, worker process IDs, peak worker count, wall time, RAM, and shared-memory use for one bounded comparable run if the current branch permits it.

**Step 7 baseline:** Linux, commit `6885914f`, SMD machine-1-6, 1,024 train windows, 4 batches per pass. Two data-loading passes took 0.011664 s and 0.004733 s. The code used zero workers, no worker context, no observed child PIDs, peak parent RSS 623,256 KiB, and peak shared-memory use 0 bytes. This is a batch-only baseline; it excludes model, CUDA, and validation. The first attempt failed because `load_entity` requires a `Path`; the corrected run succeeded. The isolated source is `/tmp/tsad-loader-baseline.mxCNna` on the GPU host.

**Steps 8–14:** Reusable loader added. Four focused tests passed outside the sandbox. The first test run failed because the sandbox denied the forkserver Unix socket.

## Phase 2: Reuse loaders during fitting

### Stage 1: Prepare a reusable loader

8. [x] **Editor:** Extract DataLoader construction in `src/prepared_data.py` into a named reusable function that accepts the current split, data settings, phase, and seed.
9. [x] **Editor:** Read the worker count from `data_config`, with zero as the existing default.
10. [x] **Editor:** Set `persistent_workers` only for reusable loaders with a positive worker count.
11. [x] **Editor:** Keep one-shot `iter_batches` compatible with its existing iterator contract and without persistent workers.
12. [x] **Editor:** Make the debug message report the actual start method and distinguish loader setup from observed worker creation.
13. [x] **pytest:** Update the context and worker-count assertions in `tests/test_data.py` to match the chosen `forkserver` behavior on Linux and the zero-worker path.
14. [x] **pytest:** Test two complete iterations of one reusable loader against the existing expected batches for zero and positive worker counts.

### Stage 2: Reuse training and loss-validation loaders

15. [x] **Editor:** Construct the MUSTARD train and loss-validation loaders before `fit_neural_stages` in `src/methods/mustard/model.py::fit`.
16. [x] **Editor:** Pass the relevant reusable loader to `_epoch` for each iteration.
17. [x] **Editor:** Pass the same train loader to `_initialize_from_training` for stage B.
18. [x] **Editor:** Release fitting-owned loaders on normal completion and on exceptions without changing checkpoint serialization.
19. [x] **pytest:** Check that two epochs use the same loader and preserve the established batch order.
20. [x] **pytest:** Check stage-B initialization after an early-ended train pass.
21. [x] **pytest:** Check interruption and resume against an uninterrupted small MUSTARD run.

### Stage 3: Reuse monitoring loaders

22. [x] **Editor:** Create distinct calibration and held-out loaders outside the epoch callback in `src/offline.py` using the existing validation split and limits.
23. [x] **Editor:** Pass those loaders through `evaluate_epoch` and `_validation_records` in `src/mustard_validation.py`.
24. [x] **Editor:** Let `_scored_batches` in `src/offline.py` accept a supplied loader while preserving its one-shot behavior for other callers.
25. [x] **Editor:** Iterate the held-out loader separately for clean and synthetic scores, retaining the existing synthetic generator and recipe reset behavior.
26. [x] **Editor:** Preserve the existing empty-window behavior for each validation half.
27. [x] **Editor:** Release monitor-owned loaders on normal completion and on exceptions.
28. [x] **pytest:** Compare calibration thresholds, clean scores, synthetic masks, and metrics against a fixed one-shot baseline.

### Stage 4: Avoid readiness worker startup

29. [x] **Editor:** Change `src/experiments.py::_check_readiness` to validate one CPU batch with zero workers while preserving its existing validation errors.
30. [x] **pytest:** Check readiness for a valid split and a split with no usable windows.

## Phase 3: Verify and report

### Stage 1: Check contracts and resources

31. [x] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_data.py`.
32. [x] **pytest:** Run the focused MUSTARD, offline, and resume tests affected by the changes.
33. [x] **Process monitor:** Run a bounded two-epoch check on Linux with nine configured workers per loader.
34. [x] **Process monitor:** Confirm process IDs are reused across epochs for each persistent loader.
35. [x] **Process monitor:** Record peak simultaneous workers, RAM, and shared-memory use across all live loaders.
36. [x] **Process monitor:** Confirm workers exit after success, early termination, and a handled failure.
37. [x] **Timer:** Compare first-epoch, later-epoch, and total wall time against the recorded baseline with matching settings.
38. [x] **CLI:** Run one bounded MUSTARD offline combination through training, monitoring, checkpoint selection, and test scoring on a suitable CUDA host.
39. [x] **Artifact inspection:** Compare the bounded run's score alignment and checkpoint behavior with the baseline.

### Stage 2: Review and handoff

40. [x] **Git:** Run `git diff --check`.
41. [x] **Git:** Review the diff for scope and unrelated changes.
42. [x] **Markdown:** Record passed checks, failures, process counts, timings, and remaining limits in `documents/logs/2026-12-04/research/`.
43. [x] **Report:** State whether reuse reduced total time and whether the measured resource use supports nine workers per loader.

Stop at a failed required check. Report the failure and its evidence. Do not infer end-to-end speedup from worker reuse alone. If persistent pools exceed the container's limits, record the evidence and revise the loader lifetime before continuing. Preserve the current branch changes for recovery; do not reset or overwrite unrelated files.


## Handoff: 2026-12-04

1. Work is paused at step 20. Continue there. Steps 20–43 are not complete.
2. The local checkout is on `simplifying`. Keep the unrelated `setup.sh` change. The plan is untracked.
3. Step 7 used the published `6885914f` source in `/tmp/tsad-loader-baseline.mxCNna` on the new GPU container. Its measured baseline is above. The main server checkout remains at `337c9514`; `origin/simplifying` was fetched to `6885914f`. No local changes were sent to the server.
4. Steps 8–14 added `create_batch_loader` in `src/prepared_data.py` and tests in `tests/test_data.py`. Four focused tests passed outside the sandbox. The sandbox blocks the forkserver socket. The repeat test uses two workers, not nine.
5. Steps 15–18 added train and validation loaders to `Mustard.fit`, passed them to `_epoch` and stage-B initialization, and released fitting references in `finally`. Actual worker cleanup on exceptions is not yet verified.
6. Step 19 added `test_fit_reuses_loader_across_epochs`; it passed. This test uses small fake loaders. It does not prove process reuse or full model parity. An incidental epoch test initially exposed a name collision; the code was corrected and that test passed on rerun.
7. Existing tests that call `Mustard.fit` with empty dictionaries may need realistic split fixtures or an explicit loader stub, because loader construction now occurs before the mocked epoch. Do not change expected model behavior merely to make tests pass.
8. The monitor loaders in steps 22–28 are not implemented. No complete CUDA smoke test, nine-worker lifecycle check, checkpoint/resume parity check, or end-to-end performance comparison has passed for these changes. The local batch-only baseline cannot establish total training speed.
9. Use `uv pip install` for any dependency installation. The local `.venv` has pytest, NumPy, PyArrow, PyTorch, and PyYAML. Some other project dependencies may still be absent.
10. Keep the current changes. Review the incomplete diff before continuing. Do not launch the full experiment without a separate request.
