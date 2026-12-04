# PyTorch DataLoader Best Practices for `iter_batches`

## Scope

This note records primary-source findings on `torch.utils.data.DataLoader` for the `iter_batches` pattern:

- per-call `DataLoader` creation per split and phase (`"offline"` or `"online"`)
- `num_workers` and `persistent_workers`
- `multiprocessing_context="spawn"` versus `"fork"` and `"forkserver"`
- `batch_size=None` and `collate_fn`
- `prefetch_factor` and `pin_memory`
- worker reproducibility with `generator` and `worker_init_fn`

## Primary Sources

1. PyTorch `torch.utils.data` documentation: <https://pytorch.org/docs/stable/data.html>
2. PyTorch Reproducibility notes: <https://pytorch.org/docs/stable/notes/randomness.html>
3. PyTorch Multiprocessing best practices: <https://pytorch.org/docs/stable/notes/multiprocessing.html>
4. PyTorch `DataLoader` source (`torch/utils/data/dataloader.py`): <https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py>
5. Python `multiprocessing` documentation: <https://docs.python.org/3/library/multiprocessing.html>

---

## 1. Worker Lifecycle and `persistent_workers`

- In `torch/utils/data/dataloader.py`, `DataLoader.__init__` sets `self._iterator = None`.
- When `persistent_workers=False` (the default) or `num_workers == 0`, `DataLoader.__iter__()` calls `self._get_iterator()` on each pass. This creates a new `_MultiProcessingDataLoaderIter` that starts the worker processes and shuts them down (`_shutdown_workers()`) when iteration ends or the iterator is garbage-collected.
- When `persistent_workers=True` and `num_workers > 0`, `DataLoader.__iter__()` stores `self._iterator` on the first pass and calls `self._iterator._reset(self)` on later passes. This keeps the worker processes and their dataset state alive across epochs on the **same** `DataLoader` instance.

**Best practice:**

- If `iter_batches` creates a new `DataLoader` inside the function for each split or phase, keep `persistent_workers=False`. Setting `persistent_workers=True` inside a per-call factory does not reuse workers across calls because the `DataLoader` object is discarded when `iter_batches` exits.
- If you want to reuse workers across multiple epochs on the same split, construct the `DataLoader` once outside the epoch loop and set `persistent_workers=True`.

Sources: [PyTorch `data.html`](https://pytorch.org/docs/stable/data.html), [`dataloader.py`](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py).

---

## 2. Start Methods (`spawn`, `fork`, `forkserver`) and `num_workers=0`

- **`spawn`** (default on Windows and macOS; optional on Linux): Starts a new Python interpreter and re-imports the main module. Entrypoints need an `if __name__ == "__main__":` guard, and `dataset`, `collate_fn`, and `worker_init_fn` must be picklable top-level objects. `spawn` avoids inherited-lock deadlocks and is safe when CUDA is already initialized.
- **`fork`** (POSIX only): Copies the parent process address space with copy-on-write for fast startup, but is unsafe in multi-threaded processes (for example, OpenMP or CUDA driver threads) because inherited mutexes can deadlock.
- **`forkserver`** (POSIX only): Starts a clean single-threaded server process that forks workers on demand. It starts faster than `spawn` and avoids `fork` thread-lock hazards.
- **`num_workers=0`**: Runs data loading in the main process with no process creation, module re-import, pickling, or shared-memory (`/dev/shm`) IPC overhead.

**Best practice:**

- Use `num_workers=0` for debugging, small in-memory datasets, or fast window slicing where `spawn` startup and IPC pickling cost more time than the computation itself.
- Keep `multiprocessing_context="spawn"` when `num_workers > 0` on macOS/Windows or when CUDA/multi-threading is active. On Linux, consider `"forkserver"` if `spawn` startup latency is high and the workload is multi-threaded.
- Ensure `WindowBatches` and `_identity_batch` are top-level picklable symbols when `num_workers > 0` with `"spawn"`.

Sources: [Python `multiprocessing`](https://docs.python.org/3/library/multiprocessing.html), [PyTorch Multiprocessing](https://pytorch.org/docs/stable/notes/multiprocessing.html), [PyTorch `data.html`](https://pytorch.org/docs/stable/data.html).

---

## 3. Manual Batching (`batch_size=None`) and `collate_fn`

- Setting `batch_size=None` (with `batch_sampler=None`) disables automatic batching (`_auto_collation = False`).
  - For a map-style `Dataset`, `DataLoader` uses a `Sampler` (`SequentialSampler` when `shuffle=False`) to pass single indices to `__getitem__`, which returns an already-batched item.
  - For an `IterableDataset`, `__iter__` yields already-batched items directly.
- `collate_fn` is **still called** when `batch_size=None`, receiving each single item returned by the dataset rather than a `list` of samples.
- If `collate_fn=None`, PyTorch uses `default_convert`, which converts NumPy arrays into `torch.Tensor` objects. Passing a top-level `_identity_batch` skips `default_convert` when `WindowBatches` already returns ready `dict` batches.

**Best practice:**

- Use `batch_size=None` with `collate_fn=_identity_batch` when `WindowBatches` constructs full batches directly (for example, contiguous window slicing), and keep `_identity_batch` at module top level so `"spawn"` can pickle it.

Sources: [PyTorch `data.html`](https://pytorch.org/docs/stable/data.html), [`dataloader.py`](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py).

---

## 4. `prefetch_factor` and `pin_memory`

- **`prefetch_factor`**: Sets how many batches each worker loads in advance (total buffered batches equal `prefetch_factor * num_workers`). The default is `2` when `num_workers > 0`, and it must be `None` when `num_workers == 0`.
  - Setting `prefetch_factor=1 if workers else None` cuts worker-queue host RAM and `/dev/shm` usage in half relative to `2`, which is useful when `batch_size=None` yields large pre-batched tensors.
- **`pin_memory`**:
  - `pin_memory=True` copies CPU batch tensors into page-locked host memory in a background thread so `.to("cuda", non_blocking=True)` can run asynchronous DMA transfers.
  - `pin_memory=False` keeps tensors in pageable host memory, avoiding non-swappable RAM pressure when running on CPU or using synchronous transfers.

**Best practice:**

- Keep `pin_memory=False` for CPU-only execution or small/synchronous workloads; enable `pin_memory=True` only when transferring batches to CUDA with `non_blocking=True` and profiling shows a speedup.
- Keep `prefetch_factor=1` when memory or `/dev/shm` is tight, or use `2` if worker fetch latency causes GPU starvation.

Sources: [PyTorch `data.html`](https://pytorch.org/docs/stable/data.html).

---

## 5. Reproducibility (`generator`, `seed`, `worker_init_fn`)

- `generator` controls random `Sampler`s (when `shuffle=True`) and sets each worker's PyTorch `base_seed` (`torch.initial_seed()`).
- When `shuffle=False`, `generator=torch.Generator().manual_seed(seed)` does not change sample order; it only seeds PyTorch's per-worker RNG when `num_workers > 0`.
- PyTorch's automatic worker seeding does **not** seed `numpy.random` or Python's built-in `random` module.

**Best practice:**

- If `WindowBatches` uses `numpy.random` or Python `random`, pass a top-level `worker_init_fn` that seeds them from `torch.initial_seed()`, or use explicit local RNG instances (`np.random.default_rng` or `torch.Generator`) seeded deterministically from `(seed, index)` inside `WindowBatches`.

Sources: [PyTorch Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html), [`dataloader.py`](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py).
