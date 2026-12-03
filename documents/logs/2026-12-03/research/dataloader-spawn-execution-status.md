# DataLoader spawn execution status

1. `iter_batches` uses `spawn` when `num_workers > 0` and no multiprocessing context when the count is zero. The SMD profile requests nine workers per active loader.
2. Data and configuration tests passed: 31 tests. Two focused interruption/resume fixture tests passed with nine workers. These do not establish real-model checkpoint parity.
3. The longer offline/online test group was interrupted at the user's request after 51 tests passed in 796.54 seconds. It did not complete. The full suite was not rerun.
4. The pinned `momentfm` and project-specified MOMENT dependencies were installed in `.venv`; `MOMENTPipeline` imported successfully. Model download and MOMENT tests remain unverified.
5. Validation of `smd_mustard` with nine spawn workers was stopped at the user's request after more than three minutes. It did not report success. No spawn CUDA smoke test or full run was completed. The nine-worker implementation repeatedly starts workers during readiness checks; the delay warrants further investigation.
6. The earlier smoke and 18-run validation occurred before the spawn change and do not verify the present implementation. The score-comparison exports are not included in the Kaggle backup allowlist.
7. The isolated `.test-deps` directory created for pytest was removed after pytest was installed in `.venv`. Other files were preserved.

Next: investigate repeated worker startup; complete validation, one bounded CUDA smoke test, score export verification, and worker lifecycle checks before the full experiment. Record any remaining test failures. Do not claim the unified plan is complete.
