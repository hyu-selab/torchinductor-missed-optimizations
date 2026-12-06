# Rerunning the extended study on CUDA

The GPU commands run the archived [baseline](../outputs/survey/code/run.py), [variant](../outputs/survey/code/variant.py), and [timing](../outputs/survey/code/bench.py) programs in fresh subprocesses. The driver copies only source code and checkpoint metadata into the new workspace. It gets the checkpoints from the [inventory](../benchmarks/README.md). The historical FX, validation, and timing records do not feed the new measurements.

## Setup and smoke test

Use Linux with CPython 3.14, development headers, a C/C++ compiler, curl, and a compatible NVIDIA driver. Reserve a free GPU with enough memory for compilation, model copies, and captured graphs. The reference machine had four RTX PRO 4500 Blackwell cards with about 32 GiB each. The runner works through one selected device at a time. Use an absolute interpreter path when launching from another directory. From the repository root, run the following commands.

```bash
bash scripts/setup.sh --gpu
export GPU_PYTHON="$PWD/.venv-gpu/bin/python"
bash scripts/run_experiment.sh --model mobilebert --pattern Q --gpu 0 --smoke --output runs/mobile-smoke
```

A compatible existing environment can supply its Python executable via `GPU_PYTHON` and package search locations via `PYTHONPATH`. The default interpreter is `python3`. Save each experiment in its own directory. A smoke test keeps the original compilation, validation, warm-up, blocking, and request path and runs a single timing process for each qualifying case. It does not estimate a confidence interval. A smoke test with a specified pattern exits unsuccessfully if it never reaches timing.

For MobileBERT Q, inspect `runs/mobile-smoke/summary.json`. The historical detector found 24 eligible Q occurrences at shape [2, 32]. Look for positive net events, L3, successful output checks, and a timed replicate with ordinary, replay, request, and local medians. This is the extended study. The preliminary Q/K experiment used sequence length 64 and a different measurement design. Pattern V for MobileBERT changes the prediction head.

## Individual and complete experiments

```bash
bash scripts/run_experiment.sh --model hf00 --pattern V --gpu 0 --output runs/head
bash scripts/run_all.sh --model tv06 --model hf00 --gpu 0 --output runs/subset
bash scripts/run_all.sh --gpu 0 --output runs/panel
```

Omit `--pattern` to attempt all detected patterns. The full panel command runs all 50 baselines, the eligible transformations, five independent timing processes per qualifying case, four single training steps, and the original supplemental checks. These include selective disabling, input shapes, the dropout control, the CaiT projection, two additional timing controls, and four photographs. The supplementary tests use the original fixed targets and can fail if a different compiler no longer identifies them. Use `--inference-only` to omit the training and supplemental cohorts. Specifying a subset, a pattern, or smoke mode also omits those cohorts. The run order is serial by panel entry, unlike the original four-device queue. The per-process timing protocol is unchanged. Different scheduling, versions, inputs, and hardware can affect results.

- Append `--dry-run` for a read-only list of IDs, chosen device, and repetition settings. It requires no CUDA installation.
- Use `--offline` after [prefetching](../benchmarks/README.md) the same directory. The runner checks existing hashes again. It does not replace a mismatched file. Correct or move that file before retrying.
- Append `--resume` to the same command with the same output directory. The runner checks configuration, code and metadata digests, and recorded runtime, verifies SHA-256 inventories of completed stages before skipping them, and moves incomplete directories under `incomplete/` before retrying. Each invocation writes a new log directory. Only a successful process with a complete result receives a completion record. If a completed file changes, use a fresh run directory. Do not edit a run while it is active.
- A failed process or incomplete record produces a nonzero exit status. Missing mappings, zero additional events, and numerical failures are experimental outcomes. The runner records them and skips ineligible timing. A request-time increase is also a valid measurement.

## Reading new data

Each run has `run.json`, `runtime.json`, a compact `summary.json`, and separate logs. The run's `outputs/survey/` directory contains `raw/<id>/status.json`, `variants/<id>-<pattern>/result.json`, compiler dumps, `timing/<case>/<replicate>/`, and optional `train/` and `extra/` data. A monitor writes invocation-specific files under `env/` when nvidia-smi is available. Monitoring and compiler logs may contain local paths or device identifiers. Review them before sharing.

For regular runs the archived statistics code produces `summary/times.csv` and related tables for complete timing cohorts. The simultaneous intervals depend on the set of qualifying cases in this run. Intervals from an individual model do not implement the original 15-case comparison family. An unrestricted panel run additionally invokes the archived supplemental aggregators. For fresh runs [summarize_gpu.py](../scripts/summarize_gpu.py) derives observations.csv and, when available, training_graphs.csv and training_comparisons.csv from observed records. It does not apply the historical case annotations or training verdicts to new measurements. The training graph counts are raw signatures, with Q disabled for training. If any stage fails, inspect summary.json and resume before interpreting aggregate tables. The compact summary uses host microseconds for requests and CUDA event microseconds for ordinary, replay, and local measurements.
