# CUDA waits in MUSTARD training

This study describes the changes to MUSTARD and RedLamp training.
It shows how we found CPU waits, changed the code, and checked the results.
The measurements use one NVIDIA L4 with PyTorch 2.9.1 and CUDA 12.8.

## How one batch reaches the GPU

```text
Prepared Parquet files
  -> NumPy arrays in CPU memory
  -> Batch of time-series windows
  -> CUDA tensor
  -> Synthetic anomalies
  -> Model and loss
```

The training process reads the prepared files before it starts training.
It builds each batch from arrays in CPU memory.
The current loader uses zero worker processes.
MUSTARD copies the feature values to CUDA before it adds synthetic anomalies.
[Batch iterator](../../../../src/prepared_data.py#L214) · [Tensor copy](../../../../src/method_runtime.py#L38) · [MUSTARD augmentation](../../../../src/methods/mustard/model.py#L289)

## What caused the waits

A CUDA synchronization call can make the CPU wait for GPU work.
For example, `.item()` reads one value from a tensor into Python.
If the tensor is on CUDA, Python must wait until that value is available.
The same rule applies to `.tolist()` when Python reads several values.
[PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization)

The original injector generated random choices on the CPU.
It copied some choices to CUDA and read them back into Python.
It also read changed positions and anomaly parameters to make detailed metadata.
These operations ran inside the sample and channel loops.
In the baseline trace, augmentation made 844,621 CUDA synchronization calls.
Batch creation made zero CUDA synchronization calls in the same trace.

## What we changed

- Keep choices on the CPU when Python uses them.
- Keep anomaly calculations on CUDA when they use CUDA tensors.
- Skip detailed metadata in MUSTARD and RedLamp training.
- Keep the class labels and masks that the loss calculation uses.
- Keep detailed metadata in the default augmentation call.
- Keep the RedLamp loss path that can build a mask from old metadata.

The change keeps the same order of random draws.
It also keeps the same number of draws.
[Sampling and metadata](../../../../src/methods/augmentation.py#L74) · [RedLamp loss and training](../../../../src/methods/redlamp.py#L168)

This example shows one CPU choice.
Python uses the integer to select a segment.
The code does not copy this integer to CUDA before Python reads it.

```python
import torch

generator = torch.Generator(device="cpu").manual_seed(6)
start = torch.randint(0, 10, (1,), generator=generator, device="cpu").item()
print(start)
```

## What the tests showed

The remote host passed 49 focused tests.
For all 74 batches in the first O0 training epoch, both versions gave identical results for these values:

- Augmented data for 18,932 windows.
- Class labels and masks.
- Class rotation and the CPU random generator state.

The two bounded O0 runs gave identical point scores and metrics on the train, validation, and test splits.
The calibration thresholds also matched.
Both runs selected epoch 2 in Stage A and epoch 1 in Stage B.
The bounded run used a maximum of 512 training windows and 128 windows per validation or test split.
[Augmentation tests](../../../../tests/test_augmentation.py) · [Execution record](../detail/detail-cuda-waits.md#execution-record)

## What the measurements showed

| Measurement | Baseline | Changed code |
| --- | ---: | ---: |
| Augmentation synchronization calls | 844,621 | 40,212 |
| Time in those synchronization calls | 4,277.73 ms | 210.93 ms |
| Augmentation copies from GPU to CPU | 713,056 | 0 |
| Batch creation synchronization calls | 0 | 0 |
| Peak CUDA memory that PyTorch allocated | 142,167,040 bytes | 142,167,040 bytes |
| Full O0 wall time | 1,209.63 s | 728.08 s |

The first five rows come from the bounded Nsight traces.
The full runs used SMD `machine-1-6`, seed 6, and 8 + 2 epochs.
The changed code made about 95% fewer synchronization calls during augmentation.
One pair of full runs showed about 40% less wall time.
This pair gives one measurement of the full-run speed change.
A repeatable change in GPU utilization remains open.

The remote workspace saved these traces as `o0-regions.nsys-rep` and `phase2-regions.nsys-rep`.
The run settings and artifact locations are in the [execution checklist](../detail/detail-cuda-waits.md#execution-record).

## What remains open

The full baseline run selected Stage A epoch 5.
The full run with the changed code selected Stage A epoch 8.
Both runs selected Stage B epoch 1.
Thus, the full runs did not give identical checkpoint selections.

Two first-epoch runs of the original code started with identical weights.
With default CUDA settings, they ended with different weights.
When we enabled deterministic cuDNN for diagnosis, the original and changed code gave identical first-epoch weights and losses.
This check covered one epoch.
The experiment still uses its original CUDA settings.

The per-batch loss reads, score transfers, and online update waits remain part of the next phases.

## Experiments for further study

1. Repeat the bounded timing runs with the changed code and no profiler.
2. Use the same GPU, data, seed, window limits, and package versions.
3. Compare the median wall time, the range, and the sampled GPU utilization.
4. Run both versions through the full O0 experiment with deterministic cuDNN for diagnosis.
5. Compare selected epochs, calibration thresholds, and point scores.
6. Follow the checklist before changing per-batch loss reporting.
7. Test loader workers only if a trace shows a material wait for CPU batch creation.

## Study questions

1. Why can `.item()` cause a wait when its input is a CUDA tensor?
2. Which measurement shows that CPU batch creation was outside the CUDA synchronization count?
3. Which checks verified random behavior after the code change?
4. Why does an exact first-epoch result leave full-run checkpoint selection open?
