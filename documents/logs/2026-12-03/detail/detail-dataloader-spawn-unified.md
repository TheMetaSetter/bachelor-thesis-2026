# Unified DataLoader and spawn plan

**Goal:** Use the shared PyTorch DataLoader with nine SMD workers and the `spawn` start method. Preserve batch order, data values, online updates and resume behavior.

**Target:** `/workspace/bachelor-thesis-2026`, branch `simplifying`, on the GPU container. This plan combines and supersedes `detail-pytorch-data-loader.md` and `detail-dataloader-spawn.md`. Preserve both source plans and all unrelated changes.

**Rules:** Run the unchecked steps in order. Stop and report a failed check. Do not run the full 18-run experiment unless the user asks. Nine is the worker count per live iterator, not necessarily per program.

## Phase 1: Shared loader

### Stage 1: Completed work

1. [x] **Git:** Record server branch and changes. The inspected commit was `6eac8d01`; existing user changes remain in the checkout.
2. [x] **SSH:** Inspect container resources. The observed CPU quota was 11.52 cores, affinity was 24 CPUs, shared memory was 11 GiB, and the GPU was a V100.
3. [x] **pytest:** Add fixed batch tests for zero and nine workers, including gaps, tail alignment, limits, timestamps, train shuffle and online order.
4. [x] **pytest:** Run the tests before implementation. Seven passed and four failed because DataLoader was not yet used.
5. [x] **Editor:** Add non-negative `num_workers` configuration with default zero.
6. [x] **Editor:** Set `num_workers: 9` for SMD.
7. [x] **Editor:** Use an ordered CPU DataLoader in `src/prepared_data.py::iter_batches`, with the existing window schedule and batch interface.
8. [x] **pytest:** Correct four tests whose assumptions excluded the existing SWaT configuration or 10-epoch profiles. Five targeted test cases passed.
9. [x] **pytest:** Run the offline, online, MUSTARD and experiment test group. It passed 60 tests under the current `fork` start method; warnings remain.

### Stage 2: Use spawn

10. [x] **pytest:** Add tests for `spawn` with nine workers and no multiprocessing context with zero workers.
11. [x] **pytest:** Run the new tests and record the expected pre-change failure.
12. [x] **Editor:** Set `multiprocessing_context="spawn" if workers else None` in `iter_batches`; preserve the other loader settings.
13. [x] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_data.py tests/test_config.py`; require all tests to pass and check all batch fields, order, limits, gaps and seeded shuffle.
14. [ ] **Skipped by user request:** The full group was interrupted after 51 passes in 796.54 s. **pytest:** Run `.venv/bin/python -m pytest -q tests/test_offline.py tests/test_online.py tests/test_mustard.py tests/test_experiments.py`; require all tests to pass.
15. [x] **pytest:** Two focused fixture tests passed (44.62 s); real-model checkpoint parity remains unverified. **pytest:** Extend and run offline and online interruption/resume tests with nine `spawn` workers; compare batch order, scores and checkpoint behavior with uninterrupted runs.
16. [x] **Python:** Installed pinned MOMENT dependencies in .venv; import passed. **Python:** Resolve the missing optional `momentfm` test dependency without removing tests; record any installation or model-download limitation.
17. [ ] **Skipped by user request:** Full suite is not re-run. **pytest:** Run `.venv/bin/python -m pytest -q` and record all results. The prior run had 258 passes and three failures because `momentfm` was missing.

## Phase 2: Server experiment gate

### Stage 1: Bounded checks

18. [ ] **CLI:** Validate `smd_mustard`; verify 18 planned runs, 8 + 2 offline epochs, W&B and Kaggle settings.
19. [ ] **tmux and CLI:** Run `.venv/bin/tsad run experiment --name smd_mustard --smoke`.
20. [ ] **Process monitor:** During the smoke run, verify nine workers per live iterator, peak concurrent workers, CPU and shared-memory use, clean worker shutdown, online order and absence of the `fork` warning.
21. [ ] **Python:** Run `scripts.compare_mustard_scores` against the smoke output and verify score/label alignment for synthetic validation and real test data.
22. [ ] **Python and process monitor:** Run at least three comparable bounded measurements for the original generator and nine-worker loader; record wall time, batch wait, aggregate worker memory, CPU quota and `spawn` startup. Do not infer end-to-end improvement from batch-only timings.

### Stage 2: Review and handoff

23. [ ] **Git:** Review the task diff and run `git diff --check`.
24. [ ] **Markdown:** Record checks, worker lifecycle, timings and remaining problems under `documents/logs/2026-12-03/research/`.
25. [ ] **Markdown:** Give the full-run and score-export commands only after the checks pass; state that the current Kaggle backup omits the comparison exports.

**References:** [PyTorch DataLoader](https://docs.pytorch.org/docs/stable/data.html), [PyTorch multiprocessing](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html), [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html).
