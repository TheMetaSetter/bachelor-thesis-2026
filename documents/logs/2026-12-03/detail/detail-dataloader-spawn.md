# DataLoader spawn plan

**Goal:** Start DataLoader workers with `spawn` on the remote `simplifying` branch. Keep nine workers for SMD and preserve batch and resume behavior.

**Current state:** `src/prepared_data.py::iter_batches` uses DataLoader with the platform default start method. Nine-worker tests produced Python's multithreaded `fork()` warning. `WindowBatches` and `_identity_batch` are module-level objects. The previous DataLoader plan stopped at the full test suite: three MOMENT tests could not import `momentfm`. Do not claim that plan is complete.

**Sources:** [PyTorch data loading](https://docs.pytorch.org/docs/stable/data.html), [PyTorch multiprocessing](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html), [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html).

## Phase 1: Change and verify

### Stage 1: Implement

1. [ ] **Git:** Record the branch, commit and existing changes on the server.
2. [ ] **pytest:** Add tests in `tests/test_data.py` that require `multiprocessing_context="spawn"` when `num_workers=9` and no multiprocessing context when `num_workers=0`.
3. [ ] **pytest:** Run the new tests and record the expected failure before the change.
4. [ ] **Editor:** Set `multiprocessing_context="spawn" if workers else None` in `src/prepared_data.py::iter_batches`; keep the other DataLoader settings unchanged.
5. [ ] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_data.py tests/test_config.py`; require passing tests and preserve batch values, order, labels, timestamps and indices.

### Stage 2: Verify runtime

6. [ ] **pytest:** Run `.venv/bin/python -m pytest -q tests/test_offline.py tests/test_online.py tests/test_mustard.py tests/test_experiments.py`; require passing tests and check interrupted/resumed behavior.
7. [ ] **CLI and tmux:** Validate `smd_mustard`, then run one bounded CUDA smoke experiment; verify nine live workers, ordered outputs, worker shutdown and absence of the fork warning.
8. [ ] **Python:** Run `scripts.compare_mustard_scores` on the smoke outputs; check alignment of scores and labels.
9. [ ] **Process monitor:** Record startup time, wall time and peak aggregate memory for `spawn`; compare with the recorded `fork` run without claiming a speedup from one trial.
10. [ ] **Git:** Review the diff and run `git diff --check`.
11. [ ] **Markdown:** Record results and remaining problems under `documents/logs/2026-12-03/research/`.

Do not start the full 18-run experiment in this plan. Stop and report any failed check. A successful smoke test does not establish that all deadlocks are impossible. Before returning to the earlier DataLoader plan, resolve or report its missing `momentfm` dependency and repeat its failed full-suite step.
