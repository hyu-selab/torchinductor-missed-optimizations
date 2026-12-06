# Evaluation guide

## Track A · Verify the stored runs

Start in a fresh checkout with Python 3.11 or later, Bash, and GNU coreutils. Python 3.14.4 was used for the reference checks. Run the following from the repository root.

```bash
bash scripts/setup.sh --cpu
bash scripts/verify_artifact.sh
bash scripts/reproduce_results.sh
.venv-cpu/bin/python -B -m unittest discover -s tests -v
.venv-cpu/bin/python -B benchmarks/make_manifest.py
cmp benchmarks/models.csv build/manifest/models.csv
cmp benchmarks/files.csv build/manifest/files.csv
```

Installation creates a Python environment without pip. All CPU analysis uses the standard library. The checksum file covers the versioned tree except itself. Verify the commit separately if authenticity matters. The checksum command detects missing or modified files. Untracked files created by a reviewer are outside the inventory.

1. [Historical replay](../analysis/replay.py) copies the survey records into a temporary directory without the summary directory. It invokes the adapted historical aggregator, workload scripts, supplemental calculations, and P/Q and V site audits. The two P/Q tables are removed before regeneration. The V audit regenerates rows in memory and compares them to the stored site index. Expect 44 matched tables and patches in `build/historical/`, plus the V check.
2. [Independent analysis](../analysis/extended.py) uses a separate graph parser, event arithmetic, timing estimators, validation gates, and comparisons to the archived tables and [fixture](../results/expected/extended.json). Inspect `build/extended/findings.csv` for all 15 headline comparisons, `architectures.csv` for the five strata, `requests.csv` for the 15 timed cases, and `training_errors.csv` for the individual training comparisons.
3. [Pilot analysis](../analysis/preliminary.py) rebuilds the pilot reports and checks block-level estimates and screen rounding. Look for `build/preliminary/effects.csv`, `screen_rounding.csv`, and `failures.csv`. The [pilot guide](preliminary.md) distinguishes the input and measurement boundaries.
4. The driver repeats the digest check after analysis. Results under build are disposable. Run the script again to regenerate them. The original per-study drivers may write beside their inputs. Use the top-level commands instead of invoking those drivers in the evidence tree.

The analyses use numerical tolerances for formatting and floating-point variation. Counts and decision labels must match exactly. A checksum mismatch stops the outer driver before computation. To inspect a numerical discrepancy in a deliberately modified disposable clone, invoke the relevant analysis script directly. Never change the fixture to make a failed test pass.

## Tracks B and C · Collect new measurements

[GPU instructions](gpu.md) cover a selected model, an individual pattern, a one-process smoke test, the complete extended experiment, monitoring, resume, and failure recovery. [Pilot instructions](pilot-reruns.md) cover each earlier experiment in a separate workspace. Use the full five-process experiment for paired uncertainty estimates. A smoke test demonstrates that a measurement path executes. Its single process does not estimate repeatability. Historical timings are not acceptance thresholds for new hardware.

## Troubleshooting

- **Checksum or CSV mismatch.** Use a fresh, complete checkout. Check line endings and compare the named row with the raw path in the evidence index. A source zip must retain empty completion markers. Do not run formatters on the archive.
- **The venv module is missing.** Install the operating system's venv component for the selected Python version. The CPU analysis also runs with an existing compatible interpreter via `bash scripts/reproduce_results.sh`.
- **Wheel or driver mismatch.** Inspect the exact [runtime](../outputs/survey/env/runtime.json). The probes require internal functions and source inspection. Installing a newer build can change the graph grammar or remove hooks. Label such a run separately.
- **Download or checksum failure.** Check provider terms, network connectivity, and the immutable revision in the file inventory. Do not silently substitute another checkpoint. Use a new directory or the documented resume procedure.
- **Insufficient GPU memory or disk.** Select an idle device and keep logs for the failed stage. Test one model first. Full-panel runs store all weights, generated code, caches, and traces outside the archive.
- **A run completes without timing.** Examine the original signature count, mapping status, event change, and numerical checks. A zero count, an unmapped candidate, or a failed gate is a valid outcome. See [methodology](methodology.md).
