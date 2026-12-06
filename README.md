# Missed optimization opportunities in TorchInductor

This replication package examines whether a change in PyTorch source can expose an existing compiler optimization and whether that change saves time. It includes a study of **50 public pretrained checkpoints**, earlier operator and model experiments, compiler evidence, and the recorded GPU measurements. No model weights are included.

## Questions and findings

1. **Where do candidate structures survive compilation?** We found 472 eligible occurrences in 18 checkpoint–pattern cases across 17 checkpoints. The other 33 had none of the three signatures.
2. **Does changing the source lead to additional optimization?** Sixteen cases across 15 checkpoints showed an increase in the target events. Fifteen cases across 14 checkpoints also passed the specified full-output comparisons.
3. **Does the resulting program run faster?** Of the 15 timed cases, five reduced local request time, five increased it, and five were inconclusive. Three reductions met the simultaneous-interval criterion. A faster individual operation or a higher event count is insufficient to predict request time.

All 50 original programs compiled and ran after two loader retries. Original eager and compiled outputs agreed within tolerance on the baseline input for 48. The [checkpoint inventory](benchmarks/models.csv) covers 20 torchvision, 15 timm, and 15 Transformers checkpoints. See [model-level results](outputs/survey/summary/models.csv), [statistical results](docs/extended-results.md), and [separate pilot results](docs/preliminary.md).

## Quick start without a GPU

Use Linux, Bash, GNU coreutils, and Python 3.11 or later. The CPU path needs no third-party Python packages, network service, or model files after cloning. Allow roughly 2 GiB of free space for the checkout and temporary analysis copies.

```bash
git clone https://github.com/hyu-selab/torchinductor-missed-optimizations.git
cd torchinductor-missed-optimizations
bash scripts/setup.sh --cpu
bash scripts/verify_artifact.sh
bash scripts/reproduce_results.sh
```

The last command checks the archive, reruns the historical analysis in temporary workspaces, independently parses FX and recomputes statistics, checks the expected values, and verifies the archive again. A mismatch exits with a nonzero status. Inspect `build/extended/findings.csv`, `build/extended/model_evidence.csv`, `build/historical/summary/`, and `build/preliminary/effects.csv`. The expected final message begins with `Reproduction succeeded`. See the [evaluation guide](docs/reproduction.md) for tests and troubleshooting.

## Method

We inspected three [optimization patterns](docs/optimization-patterns.md). Q exposes two matrix products for frozen weight concatenation. P expresses a channel projection as products inside a reduction. V moves addition next to matrix multiplication to expose addmm. Source rewrites use hand-selected rules and model-specific mappings. We compared original and rewritten graphs, compiler events, generated code, and outputs. Eligible cases advanced to five independent timing processes. The primary endpoint includes in-memory input preparation, device transfers, the complete forward pass, and host argmax. Manual CUDA Graph replay and resident-input calls are separate measurements. The [protocol](docs/methodology.md) specifies validation gates, controls, and interval calculations.

## Run a new GPU experiment

Use a compatible NVIDIA device on Linux, CPython 3.14 with pip, development headers, a C/C++ compiler, and curl. The original host had four RTX PRO 4500 Blackwell GPUs with about 32 GiB each. The driver uses one selected GPU at a time. Check the [environment](environment/README.md) and [download requirements](benchmarks/README.md) first.

```bash
bash scripts/setup.sh --gpu
export GPU_PYTHON="$PWD/.venv-gpu/bin/python"
bash scripts/run_experiment.sh --model mobilebert --pattern Q --gpu 0 --smoke --output runs/mobile-smoke
```

This downloads and verifies MobileBERT, checks for candidates, tests the Q rewrite, and runs one timing replicate if eligible. Read `runs/mobile-smoke/summary.json` and its logs. Omit `--smoke` and choose a fresh directory for five processes. To schedule the entire extended study, including training diagnostics and supplementary controls, run the following command separately.

```bash
bash scripts/run_all.sh --gpu 0 --output runs/full
```

The full study requires substantial download, disk, and GPU resources. See [GPU options and resume behavior](docs/gpu.md) and the [pilot rerun instructions](docs/pilot-reruns.md).

## Repository and data availability

| Path | Contents |
|---|---|
| [benchmarks](benchmarks/) | Model identifiers, input shapes, revisions, download URLs, and file digests |
| [outputs/survey](outputs/survey/) | Extended study code, raw and retry traces, variants, timing blocks, controls, training, and archived tables |
| [outputs](outputs/) | Separate pilot programs and results, environment records, and upstream notices |
| [analysis](analysis/) and [results/expected](results/expected/) | CPU reconstruction, independent estimators, and regression fixtures |
| [scripts](scripts/) and [tests](tests/) | Installation, verification, CUDA execution, and driver tests |
| [checksums](checksums/) | SHA-256 inventory and export provenance |

The files required for CPU verification are in Git. No Release asset, Git LFS object, external data store, or account is required. The [data dictionary](docs/data-dictionary.md) and [evidence map](docs/evidence.csv) connect the claims to the records.

## Limitations and reuse

This is a purposive sample with related checkpoints, fixed inputs, and version-specific internal compiler hooks. The recorded numerical comparisons do not prove semantic equivalence. The release does not include every intermediate tensor, and new hardware or software can change the results. P also changes the implementation of the projection. A timed difference cannot automatically be attributed to fusion. See [limitations](docs/limitations.md).

Cite this software by [title, version, and commit](CITATION.md). No general license has been selected for the original research materials. Review the [third-party notices and rights statement](NOTICES.md) before redistribution.
