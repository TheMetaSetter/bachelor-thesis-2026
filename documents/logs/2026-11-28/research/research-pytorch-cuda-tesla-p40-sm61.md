# Research: PyTorch and CUDA Wheels for NVIDIA Tesla P40 (`sm_61`)

Date: 2026-11-28

## 1. Problem

The target machine has these specifications:

- GPU: NVIDIA Tesla P40 (Pascal architecture, CUDA compute capability `sm_61`)
- OS: Ubuntu 22.04 `x86_64`
- Python: `3.12` (`requires-python = ">=3.12"` in [pyproject.toml](file:///Users/conquerormikrokosmos/Downloads/LAPTOP%20MAC/MYUNIVERSITY/%C4%90A%CC%A3I%20HO%CC%A3C%20QUO%CC%82%CC%81C%20GIA%20TPHCM/%C4%90H%20KHOA%20HO%CC%A3C%20TU%CC%9B%CC%A3%20NHIE%CC%82N/Khoa%CC%81%20lua%CC%A3%CC%82n%20to%CC%82%CC%81t%20nghie%CC%A3%CC%82p/bachelor-thesis-2026/pyproject.toml))

Default `pip` installation of `torch==2.9.1` from PyPI installs the CUDA 12.8 (`cu128`) wheel.
That build supports `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`, and `sm_120`.
It fails on Tesla P40 (`sm_61`) and tells the user to install a CUDA 12.6 (`12.6`) build from [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/).

## 2. PyTorch Architecture Support (`sm_61` vs `cu126` and `cu128`)

1. Starting in the PyTorch 2.8 and 2.9 release cycle, PyTorch removed Maxwell, Pascal (`sm_60`, `sm_61`), and Volta (`sm_70`) support from CUDA 12.8 (`cu128`) and CUDA 12.9 (`cu129`) wheels.
   - Primary source: [https://github.com/pytorch/pytorch/issues/157517](https://github.com/pytorch/pytorch/issues/157517)
2. PyTorch kept legacy architecture support in CUDA 12.6 (`cu126`) builds as the fallback path for older GPUs.
   - Primary source: [https://github.com/pytorch/pytorch/issues/157517](https://github.com/pytorch/pytorch/issues/157517)
   - Primary source: [https://github.com/pytorch/pytorch/issues/160575](https://github.com/pytorch/pytorch/issues/160575) (reports that `2.8.0+cu126` on Windows missed Maxwell kernels and was fixed for `2.8.1`).
3. Official `cp312` `linux_x86_64` wheels for `torch==2.9.1+cu126` and `torchvision==0.24.1+cu126` exist on the PyTorch CUDA 12.6 index:
   - Index URL: [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)
   - `torch` wheel: [https://download.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-linux_x86_64.whl](https://download.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-linux_x86_64.whl)
   - `torchvision` wheel: [https://download.pytorch.org/whl/cu126/torchvision-0.24.1%2Bcu126-cp312-cp312-linux_x86_64.whl](https://download.pytorch.org/whl/cu126/torchvision-0.24.1%2Bcu126-cp312-cp312-linux_x86_64.whl)
4. Unverified detail: This research did not run `torch.cuda.get_arch_list()` on `torch==2.9.1+cu126` on Linux `x86_64`. Whether `torch==2.9.1+cu126` includes `sm_61` directly or relies on `sm_60` PTX is unknown until tested on the target host.

## 3. Impact on `pyproject.toml` Dependencies

From [pyproject.toml](file:///Users/conquerormikrokosmos/Downloads/LAPTOP%20MAC/MYUNIVERSITY/%C4%90A%CC%A3I%20HO%CC%A3C%20QUO%CC%82%CC%81C%20GIA%20TPHCM/%C4%90H%20KHOA%20HO%CC%A3C%20TU%CC%9B%CC%A3%20NHIE%CC%82N/Khoa%CC%81%20lua%CC%A3%CC%82n%20to%CC%82%CC%81t%20nghie%CC%A3%CC%82p/bachelor-thesis-2026/pyproject.toml):

- `torch==2.9.1` (core dependency)
- `numpy==2.4.4` (core dependency)
- `torchvision==0.24.1` (`moment` optional extra)
- `momentfm` (`moment` optional extra, pinned to commit `38f7310ad594100747ca2a8357e9c7ca7d323e0e`)

Compatibility findings:

1. **Matching `torchvision` version**: `torch==2.9.1` pairs officially with `torchvision==0.24.1` in the `cu126` index ([https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)). No version change is needed in `pyproject.toml` when using `--index-url https://download.pytorch.org/whl/cu126` (or `extra-index-url`).
2. **`numpy==2.4.4` compatibility**: PyTorch `>=2.3` (including `2.9.1`) supports NumPy 2.x. `momentfm` requires `numpy>=1.25.2` and `torch>=2.0.1` ([https://github.com/moment-timeseries-foundation-model/moment](https://github.com/moment-timeseries-foundation-model/moment)). Moving from `torch==2.9.1` (PyPI `cu128`) to `torch==2.9.1+cu126` does not change Python or NumPy version pins.
3. **Other dependencies**: `pandas==2.3.3`, `pyarrow==23.0.1`, `PyYAML==6.0.3`, `textual==8.2.8`, `tqdm==4.67.3`, `scipy==1.16.3`, `scikit-learn==1.7.2`, `skops==0.13.0`, `stumpy==1.14.1`, `einx==0.4.3`, `transformers==4.57.6`, and `huggingface-hub==0.36.2` do not depend on the CUDA wheel variant.

## 4. Recommended Action and Fallback

1. Install the CUDA 12.6 wheels for the pinned versions on the Ubuntu 22.04 machine:
   ```bash
   pip install --force-reinstall torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
   ```
2. Verify `sm_61` support on the target machine before running experiments:
   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
   ```
3. Fallback if `2.9.1+cu126` still rejects `sm_61` at runtime: test `torch==2.8.0` + `torchvision==0.23.0` (`cu126`), or `torch==2.6.0` / `2.5.1` (`cu124` or `cu121`) if `sm_61` kernels are missing in `2.9.1+cu126`.
