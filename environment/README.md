# Reference environment

The [system snapshot](../outputs/environment/runtime.json), [OS record](../outputs/environment/os-release.txt), [toolkit output](../outputs/environment/nvcc.txt), [survey snapshot](../outputs/survey/env/runtime.json), and [compiler excerpts](../outputs/survey/env/compiler.txt) describe the recorded machine. The archive and the rerun environments have separate purposes.

| Component | Recorded value |
|---|---|
| OS and CPU | Ubuntu 26.04.1 LTS, Linux x86-64, kernel 7.0.0-43-generic. See [CPU inventory](../outputs/environment/lscpu.txt). |
| Devices | Four NVIDIA RTX PRO 4500 Blackwell GPUs, 32,623 MiB each. The original panel used all four devices across jobs, one device per process. |
| Driver and toolchain | Driver 595.99.02, system nvcc 13.0.48, CUDA runtime 13.2, Python cuda-toolkit package 13.2.2 |
| Libraries | cuDNN 9.26.0.51, cuBLAS 13.4.1.3, Triton 3.9.0 |
| Python and PyTorch | CPython 3.14.4, PyTorch 2.15.0+cu132, commit d0f2af8b66b20da4baa50644c0cd3f887a2eae2e |
| Model libraries | torchvision 0.29.2, timm 1.0.31, Transformers 5.25.0, Pillow 13.0.0 |

## Installation

CPU verification uses Python 3.11 or later, Bash, and GNU coreutils. Python 3.14.4 is the tested interpreter. From the repository root, run `bash scripts/setup.sh --cpu`. This creates an isolated standard-library environment with no pip dependencies. No CUDA, model files, or Internet connection are needed once the repository is present.

For CUDA reruns, use Linux x86-64, CPython 3.14 with pip and development headers, a C/C++ compiler, curl, and a compatible driver. Run `bash scripts/setup.sh --gpu` in a fresh checkout. The [setup script](../scripts/setup.sh) builds .venv-gpu with the [base pins](../outputs/environment/requirements.txt) and a separate [model dependency layer](../outputs/model/source/model-deps.lock). The layers intentionally retain two filelock versions. The front layer takes precedence as it did in the recorded environment. The script adds torchvision, Pillow, and timm at their recorded versions. On the reference platform the standard torch 2.15.0 wheel reports 2.15.0+cu132 at runtime. The installer checks the exact commit and device availability. It does not build PyTorch from source. Use `export GPU_PYTHON="$PWD/.venv-gpu/bin/python"` before launching the [GPU driver](../docs/gpu.md).

## Settings and differences

The extended study uses evaluation mode, FP32, IEEE matmul and cuDNN settings, static shapes, fullgraph=True, dynamic=False, the Inductor backend, and no automatic CUDA Graph capture. It disables max autotuning, FX graph caches, and AOT autograd caches. The original jobs shared lower-level compilation caches. The new driver creates separate caches per run. Freezing is enabled for Transformers inference and disabled for vision and training. The model seed is 1974. See [methodology](../docs/methodology.md) for input, ordering, and training seeds.

The [original environment script](../outputs/survey/code/env.sh) sets TORCHINDUCTOR_COMPILE_THREADS=3 and OMP_NUM_THREADS, MKL_NUM_THREADS, and OPENBLAS_NUM_THREADS to 1. The new driver sets CUDA_VISIBLE_DEVICES, cache roots, and offline Hub loading after explicit downloads. Checkpoint preparation itself needs network access unless the verified inputs are already staged. Pilot configurations vary. For instance, the MobileBERT Q/K follow-up uses two compile threads, freezing, and length 64. The earlier Falcon test changes only the first projection and uses four compile threads. Refer to each original launcher. The runner schedules the extended panel serially on the selected GPU. The original multi-GPU scheduling, clocks, and background activity cannot be recreated exactly.
