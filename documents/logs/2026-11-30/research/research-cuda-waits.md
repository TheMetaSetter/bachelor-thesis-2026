# CUDA wait research

Reviewed revision `1ec88383672aa7e86c3af277af350a049ecd4271` on `simplifying`.
An AST scan covered all 42 Python files under `src/`.
A text scan covered scalar conversions, transfers, synchronization, tensor-dependent conditions, and indexing candidates.
The review traced the relevant values from their producers to their consumers.
This is source evidence. The measured cost on CUDA is open.

## Current flow

`cli.py` dispatches a standalone run or an experiment.
`offline.py` and `online.py` load prepared data.
`prepared_data.py:214` uses NumPy to gather windows in CPU memory.
`method_runtime.py:38` converts the feature array to a float32 tensor on the configured device.
Offline calibration and reporting expect CPU score records.
Online scoring records each window before adaptation.
The next online score can depend on the preceding update.
See [offline scoring](../../../../src/offline.py#L82) and [online stream](../../../../src/online.py#L342).

## Findings by method and boundary

| Path | Current wait or boundary | Proposed disposition |
| --- | --- | --- |
| `methods/augmentation.py:50,76,98,137,285` and `methods/anomaly_families.py:8–429` | MUSTARD and RedLamp inject on device tensors. Python-owned choices go CPU → CUDA → Python. CUDA `nonzero()` plus one `.item()` per point builds channel metadata. Noise, averaging, cutoff, and other families also read scalar values. | Keep host decisions on CPU, retain tensor scalars for tensor arithmetic, and gate detailed metadata at the producer. Keep `augment()` defaults and RedLamp's metadata fallback. |
| `methods/mustard/model.py:289,346`, `losses.py:9,21,30` | Training and validation read total and term losses each batch. O0/O1/O2 share the reconstruction branch and its boolean gather. Stage A O1 uses dynamic normal/anomaly groups. Stage A O2 gathers clean tokens. | Batch metric reads at the epoch boundary. Start with the shared reconstruction term. Profile the variant-specific paths before changing them. |
| `methods/mustard/model.py:175,202`, `retrieval.py:58` | Stage initialization gathers dynamic groups. Radius calibration reads unique codeword IDs with `.tolist()`. Clustering repeatedly indexes or gathers members. | Measure initialization separately. Preserve class fallback, deterministic seeding, empty clusters, counts, and q99 radii. Change only if the trace justifies it. |
| `methods/mustard/model.py:216,261,271`, `retrieval.py:10`, `score_outputs.py:49` | Main score, triage, and uncertainty cross to the CPU separately. Stochastic retrieval draws CPU random tensors and copies them to CUDA. Scoring and eligible updates can stage the same features twice. | Group score transfers at the existing boundary. Consider staging reuse only if it fits existing contracts. Keep the CPU random stream and draw order. |
| `methods/mustard/signature_verification.py:51,70`, `online_update.py:19,85`, `contrastive.py:62` | Verification reads signatures twice and sets mask entries from Python. Verified updates branch on CUDA masks. A2 contrastive loss uses `nonzero()`, dynamic masks, and Python truth tests. Updates check loss finiteness and return a scalar. | Reuse one host signature representation and construct masks as whole tensors. Profile A2 separately. Preserve no-update reasons and finiteness checks before the optimizer step. |
| `methods/candi.py:118,143,162,183,244,269` | Fits with a scalar loss read per batch. Score, latent representation, and calibration arrays use device-to-host copies. Online CPU Mahalanobis gating consumes scores and latent features. Update returns a loss scalar. | Batch training statistics. Group compatible outputs after computation, including validation references where useful. Keep the float64 covariance and inverse, cutoff, update queue, and score shapes. |
| `methods/m2n2.py:77,89,147,173` | Fits with per-batch scalar reads. Online sends recorded host scores back to CUDA, then reads a finite check and normal count. The update loss check and returned loss also cross to the host. | Batch training statistics. Check alignment, finiteness, and strict threshold on the existing host scores where parity holds. Transfer the resulting mask if needed. Preserve scoring trend state and whole-window loss denominator. |
| `methods/moment.py:83,117` | Linear probing reads a loss scalar per batch. Scoring transfers a required NumPy result. Zero-shot only scores. | Batch statistics for linear probing. Keep the scoring boundary and both modes. |
| `methods/redlamp.py:98,168,180` | Per-batch scalar reads and shared augmentation. Reconstruction and probability outputs transfer separately. The native injector provides `cell_mask`. A fallback consumes detailed metadata when the mask is absent. | Batch statistics and group compatible score outputs. Preserve fallback, class calibration, and skipped singleton batches. |
| `methods/iforest.py`, `methods/kmeans_ad.py`, `methods/stumpy_channel_ab.py` | Current models run on CPU arrays through scikit-learn or STUMPY `mass`. | Verify the CPU paths. CUDA conversion is outside this change. |
| `method_runtime.py:38`, `prepared_data.py:214` | One CPU iterator builds batches. Tensor conversion transfers features to the target device. | Measure these as separate regions. Consider bounded pinned input transfer only if transfer cost warrants it. Loader workers need a separate workload decision. |
| `artifacts.py:336,384,460,546`, `online.py:342,518` | Torch snapshot writing may copy device tensors and also does host serialization and durable writes. Online commits every eight windows, on interrupt, and at completion. NumPy `.item()` in the serializer is a CPU operation. | Measure checkpoint work separately. Keep commit timing, hashes, RNG state, and tested interruption recovery. |
| `offline.py:82`, `mustard_validation.py:39,109`, `scoring.py`, `protocols.py` | Some synthetic evaluation starts with CPU tensors. Score assembly, calibration, metrics, and public online validation have CPU consumers. | Preserve the CPU contract and separate required transfers from repeated small reads. |

## Source coverage

- Runtime, data, and status files reviewed: `__init__.py`, `artifacts.py`, `cli.py`, `config.py`, `dataset_picker.py`, `dataset_selection.py`, `encoders.py`, `experiments.py`, `integrations.py`, `method_runtime.py`, `offline.py`, `online.py`, `prepared_data.py`, `progress.py`, and `tui.py`.
- Score, validation, and report files reviewed: `budgeted_vus.py`, `evaluation_metrics.py`, `mustard_validation.py`, `protocols.py`, `reporting.py`, and `scoring.py`.
- All method files reviewed for CUDA waits: every Python module directly in `src/methods/` and under `src/methods/mustard/`. `candi_adapter.py` and `encoders.py` perform tensor operations but showed no direct host scalar read on the traced paths. MUSTARD `state.py` and `verification_buffer.py` handle restore or state movement. Treat those separately from scoring and training loops.

## Pinned dependency checks

PyTorch 2.9.1 checks gradient finiteness in Python when `error_if_nonfinite=True`.
The CANDI profile enables gradient clipping.
Keep its raise-before-update behavior and measure the wait.
PyTorch 2.9.1 also copies device storage to CPU when writing a checkpoint.
Keep this boundary separate from model time.
Explicit class counts in `one_hot()` avoid a class-count read on CUDA.
See [gradient clipping](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/utils/clip_grad.py#L98-L107), [serialization](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/serialization.py#L1135-L1168), and [one-hot encoding](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/Onehot.cpp#L45-L65).

## References

- [PyTorch tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization)
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Agreed thesis terms](../../../specs/definitions.md)
- [Proposed protocol rules](../../../specs/protocol-validation-rules.md)
- [Test commands](../../../../tests/README.md)

The preference file points to a missing singular `documents/spec/` terminology path.
The matching terminology note is in [legacy specs](../../../legacy-specs/experiment-terminology-next-version.md).
The current-protocol snapshot names older source paths. Use the active source to establish behavior and the proposed protocol as a cross-check.
