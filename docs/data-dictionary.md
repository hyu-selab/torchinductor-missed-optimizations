# Data dictionary and export history

All paths in this section are relative to [outputs/survey](../outputs/survey/) unless stated otherwise. The [evidence map](evidence.csv) uses paths from the repository root. The pilot studies have their own [index](preliminary.md).

| Record | Meaning |
|---|---|
| env/panel.csv and env/weights/ID.json | Fixed ordering, library, model, architecture group, freezing flag, checkpoint digests, and original preparation metadata. The [download inventory](../benchmarks/files.csv) also resolves revisions for reused checkpoints. |
| raw/ID/status.json, retry/ID/status.json | Original program, input, loading state, compilation, eager module hooks, comparison counts, and post-grad scan. Select a completed retry first. The failed attempts remain present. |
| variants/CASE/result.json | Selected modules, original and modified functions, instrumented compilations, signature counts, event lists, and output-level checks. An unmapped record has no measured effect. |
| torchinductor directories | Readable and transformed FX, scheduler IR before and after fusion, and generated wrappers where recorded. Treat Python dumps as evidence, never as an installation script. |
| timing/CASE/REP/ | env.jsonl records device, seed, and order. compile.jsonl and site.jsonl record initial calls. verify.jsonl contains output checks. times.jsonl records per-call block averages in microseconds. whole.done and done are completion markers. |
| train, train-retry, extra | Separate training diagnostic, corrected training attempt, shape and blocking controls, local measurements, photograph comparisons, and supplementary 2 × 2 experiments. |
| env/monitor.jsonl | GPU samples and process labels. Join sampled processes by device and PID, keeping sample time. Device UUIDs have been replaced consistently. |
| summary/baseline.csv, models.csv, cases.csv | One baseline per checkpoint, descriptive inference and training rows, and one row per eligible checkpoint–pattern case. The model table has repeated IDs. Count unique inference IDs for prevalence. |
| summary/occurrences.csv | One row per raw structural occurrence. The eligible field applies the study policy. Graph nodes are local to a trace. |
| summary/source.csv, diff, fx_changes.csv, codegen.csv | Source location and patch, operator count deltas, and per-arm code evidence. If additional graphs were traced during validation, use the primary A and B paths in codegen.csv. |
| summary/correctness.csv | One row per case, input, pair, and output. outside counts values beyond tolerance. nonfinite and bits count nonfinite pairs and bit differences. The two error counts can overlap. |
| summary/process.csv, times.csv, throughput.csv, initial.csv | Process medians, timing comparisons and confidence limits, request throughput, and first-call summaries. Positive reduction_pct denotes less time. change_pct has the opposite sign. Variances use squared units. |
| summary/trials.csv, blocks.csv, monitor.csv, workload.json | Recorded process, block, and call totals and sampled competition. A block average cannot recover per-call tail latency. |
| literature/pq-audit.csv, pq-screens.csv, v-audit.csv | Site correspondence and screening diagnostics. The original folder name is retained for compatibility. |
| summary/extra_*.csv, photos.csv, training.csv | Supplemental trials, shape and ablation checks, photographs, and forward/backward evidence. Do not pool with inference. |

Empty values denote inapplicable or unavailable fields. A numerical zero is a measurement or count. The labels unmeasured and inconclusive distinguish absence of timing from an observed comparison that did not clear the threshold.

## What changed for distribution

- Original files remain separate. [Survey origins](../checksums/survey-origin.csv) and [pilot origins](../outputs/preliminary-provenance.csv) record original hashes. The latter uses paths relative to outputs. [Distributed hashes](../checksums/SHA256SUMS) apply to the actual exported files. A normalized hash need not equal its original.
- Personal root paths and device identifiers were replaced with neutral labels. Historical /workspace paths are descriptive. Scripts locate inputs relative to their own location or a fresh run directory. Headers, verdicts, and explanatory text were translated. Numerical observations, seeds, comparison order, and failed attempts retain their original meaning.
- Some original training table cells were case-specific annotations. The distributed historical replay derives training occurrences and the joint validation outcome from recorded graphs and comparisons. The independent verifier checks the underlying pair counts. Site audits use saved records to check coverage. The pilot calibration entry point compares the saved graphs with env/calibration.json without overwriting it. Fresh GPU runs use a separate summary generator.
- Nonessential reports, local setup material, caches, redundant archives, and model weights are excluded. No raster figures or PDFs from prior reports are required. Relevant evidence appears as text, CSV, JSON, JSONL, patches, and gzip-compressed text. Pilot input substitutions and externally retrieved examples are described in [pilot reruns](pilot-reruns.md).
