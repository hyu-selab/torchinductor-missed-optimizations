# Extended study of 50 public checkpoints

The study covers 50 pretrained checkpoints selected for coverage and feasibility. Several models were already familiar from earlier work. The panel does not support an estimate of prevalence across all PyTorch models. All counts on this page refer to the extended study alone.

## Independent CPU audit

From the repository root, run `python3 -B analysis/extended.py`. The script uses only the standard library. It reads the published evidence and writes new tables under `build/extended/`. A missing record, an unexpected comparison, or a numerical discrepancy causes the command to fail. The [reported totals](../results/expected/extended.json) enter the audit only after the new estimates are computed.

- The [independent implementation](../analysis/extended.py) parses the archived FX assignments without executing generated Python. It reconstructs the candidate nodes and compares their identities and operator counts with each recorded scan. It applies the freezing filter to Q and checks both original and modified graphs against the observed compiler events.
- The audit checks the exact set of input seeds and comparison pairs and recomputes pass/fail decisions from all recorded output comparisons. Raw output tensors were not archived in full. An auditor can check the recorded violation counts and the resulting decisions but cannot recompute every elementwise error at a different tolerance.
- It recomputes block summaries, process-level statistics, timing decisions, throughput, first-call costs, control comparisons, and the study totals. It uses an analytic inverse of the four-degree-of-freedom Student distribution as an independent check on the historical numerical search. It checks 20 archived tables by row key, including all 101 timing rows and 2,040 process summaries. Numeric estimates allow relative error of 1e-9 or absolute error of 1e-8 to accommodate floating-point order. Integral counts and decision labels must agree exactly.
- The [translated historical analysis](../analysis/replay.py) separately regenerates the original tables and patches. The two audits share the evidence and the definitions of the study, but the independent audit imports neither the historical statistics functions nor the original graph scanner.

The independent audit matched the following reported counts. The generated `findings.csv` contains each comparison, including the difference and verification status.

| Stage or observation | Checkpoints | Model–pattern cases | Candidate occurrences in retained cases | Net events in retained cases |
|---|---:|---:|---:|---:|
| Baseline compiled and executed | 50 | — | — | — |
| Baseline passed the numerical check | 48 | — | — | — |
| L0 / L1, signature and documented obstruction | 17 | 18 | 472 | 370 |
| L2, concrete rewrite tested | 16 | 17 | 469 | 370 |
| L3, additional optimization evidence | 15 | 16 | 466 | 370 |
| L4, L3 and all required output checks passed | 14 | 15 | 370 | 346 |
| L5, primary request-time reduction | 5 | 5 | 142 | 142 |
| Reduction supported by simultaneous intervals | 3 | 3 | — | — |

The baseline output check and the candidate search both cover the full panel. A baseline failure does not remove a checkpoint from the search. The 33 checkpoints with no signature remain in [baseline.csv](../outputs/survey/summary/baseline.csv). The model count is smaller than the case count because MobileBERT matches Q and V. L1 reflects the original study's interpretation of the graph obstruction. The audit does not infer that the matcher attempted and rejected each site.

**Two different counts happen to equal 370.** One is the total number of net events in the study. The other is the number of original occurrences in the L4 cases. Only 346 net events are in cases passing L4. A candidate occurrence need not correspond to a unique compiler event. For example, Falcon has 96 V occurrences and 24 net events. P records the product reaching a reduction as pointwise IR and is a different form of evidence from a named Q or V rewrite callback.

| Architecture group | Checkpoints | With candidates |
|---|---:|---:|
| CNN | 25 | 10 |
| ViT or hybrid | 10 | 2 |
| Encoder only | 8 | 2 |
| Decoder only | 4 | 2 |
| Encoder–decoder | 3 | 1 |

See the [panel](../outputs/survey/env/panel.csv) for the study's classification of individual models. Its library split is 20 torchvision, 15 timm, and 15 Transformers checkpoints. See [funnel.csv](../outputs/survey/summary/funnel.csv) for separate Q, P, V, and planned-rewrite counts. T5 and SmolLM2 extend the original vector-bias rewrite to residual additions. Their candidates were in the initial scan. Excluding those two rewrites leaves 13 models and 14 cases at L3, then 12 models and 13 cases at L4.

## Baseline and transformation outcomes

The first attempts at DenseNet-121 and BERT-tiny failed during model loading. The former had incompatible legacy state-dictionary keys, the latter lacked the model type expected by automatic loading. The successful retries used the recorded checkpoints. The original attempts remain under `raw/`. The initial training attempt for BERT-tiny also failed because the earlier record lacked site metadata. The audit prefers completed retries in `retry/` and `train-retry/`.

- **AlexNet, tv07.** The baseline had 83 values outside tolerance and no candidate.
- **Falcon-RW-1B, hf01-V.** The baseline had 149,674 values outside tolerance. Both compiled arms failed against original eager output on all three inputs. Comparing the two compiled arms passed. The case stopped at L3. The earlier isolated QKV experiment had a different scope.
- **Swin-T, tv17-V.** Three occurrences were detected, but the study did not establish a safe direct rewrite for a residual with multiple consumers. No transformed run or timing exists.
- **EdgeNeXt, timm07-V.** The modified graph lost the signature and passed the output checks. It had no extra addmm handler calls, so the case stopped at L2.

The [comparison records](../outputs/survey/summary/correctness.csv) cover 228 output comparisons across 17 mapped cases. Each case has four pairs on each of three inputs, with both heads checked for MobileBERT. The first input uses a transformed image or cloned CPU token IDs. The other two use CUDA seeds 7 and 37. The pairs are original eager against modified eager, original eager against each compiled arm, and original compiled against modified compiled. The implementation checks FP32 dtype and shape, rejects nonfinite values, and counts violations of `abs(b-a) <= 0.0005 + 0.0001 * abs(a)`, where a is the first member of the pair. The relative term matters for large logits. Passing this gate does not imply bitwise equality, formal equivalence, or unchanged task accuracy.

## Request timing

The primary endpoint is a closed-loop, single-GPU request measured on the host. It starts with a decoded image in memory or prepared CPU token IDs. It includes image preprocessing or token cloning, device transfer, compiled forward execution, full output transfer back to the CPU, and host argmax. It excludes disk and network access, image decoding, tokenization, queueing, and compilation. The [protocol](../outputs/survey/env/protocol.txt) and [timing addendum](../outputs/survey/env/performance-addendum.txt) distinguish the original priority subset from the later decision to time all eligible cases.

Each row below uses five fresh processes. A positive percentage means a time reduction. The interval is the unadjusted paired 95% interval for A versus B. Each decision also depends on the independently compiled baseline P and the same-object repeat AA. P as an arm label is distinct from the convolution signature P.

| Case | Request reduction, % [95% CI] | Primary decision | Simultaneous decision |
|---|---:|---|---|
| tv00-P | 1.08 [0.63, 1.53] | Reduction | Inconclusive |
| tv03-P | 3.39 [3.08, 3.69] | Reduction | Reduction |
| tv04-P | 7.91 [7.30, 8.51] | Reduction | Reduction |
| tv06-P | 0.54 [0.07, 1.01] | Inconclusive | Inconclusive |
| tv12-P | 12.20 [11.59, 12.80] | Reduction | Reduction |
| timm02-P | −0.01 [−0.34, 0.32] | Inconclusive | Inconclusive |
| timm08-P | 0.28 [−0.59, 1.13] | Inconclusive | Inconclusive |
| timm09-P | −0.07 [−0.86, 0.71] | Inconclusive | Inconclusive |
| timm10-P | 1.05 [0.63, 1.47] | Reduction | Inconclusive |
| timm11-V | −1.95 [−2.39, −1.51] | Increase | Increase |
| hf00-Q | −5.47 [−7.29, −3.68] | Increase | Increase |
| hf00-V | −2.20 [−4.54, 0.10] | Inconclusive | Inconclusive |
| hf02-V | −19.88 [−21.70, −18.09] | Increase | Increase |
| hf03-V | −4.13 [−4.75, −3.51] | Increase | Increase |
| hf10-V | −10.92 [−11.81, −10.04] | Increase | Increase |

The five primary reductions, five increases, and five inconclusive cases exhaust the 15 timed cases. The three simultaneous reductions were EfficientNet-B0, RegNet-Y-400MF, and EfficientNet-B1. These are findings about the transformed programs under the specified request workload. The control results below limit causal attribution to a single compiler mechanism.

### Estimator and control logic

The [measurement driver](../outputs/survey/code/bench.py) randomizes compilation order and warms each compiled arm for 15 calls before manual capture. It checks eager versus compiled outputs and compiled versus replay outputs. Each measurement mode has five further warm-up calls per label. The driver shuffles modes and rotates randomized arm orders over three cycles, producing 12 blocks per arm or 18 with both off arms. A request block averages three calls. Ordinary and manual replay blocks each average six calls. Local timing uses two cycles with three labels, six blocks per label, and 32 calls per block. Two residual rewrites have no local timing. GPU estimates use CUDA events and synchronized host time is recorded separately. No outlier deletion is applied.

For each mode and arm, the unit of analysis is the median of a process's block averages. For each pair of arms, form five paired log ratios log(B/A), compute the mean and a two-sided Student interval with four degrees of freedom, and transform the result by 100 × (1 − exp(x)), reversing the endpoints. The separate arm means in [times.csv](../outputs/survey/summary/times.csv) are arithmetic means of process medians. Dividing those two means need not reproduce the paired estimate. Throughput uses total calls divided by total observed request time and has a separate [table](../outputs/survey/summary/throughput.csv).

The primary rule requires positive lower interval endpoints against A and P and an A-versus-B point reduction strictly larger than both 1% and the absolute A-versus-AA estimate. An increase uses the symmetric rule. The sensitivity analysis uses Bonferroni intervals for two contrasts in each of 15 eligible cases. The family comprises 30 request contrasts. Applying this multiplier in the auxiliary timing tables does not give a simultaneous guarantee across all secondary modes. No other timing mode can promote a case to L5.

## Attribution and sensitivity

In the selective-disabling runs the contrast in microseconds is (A − B) − (Aoff − Boff). The three primary request contrasts are 8.02 [−55.65, 71.68] for tv00-P, 61.57 [6.11, 117.02] for tv03-P, and −429.17 [−564.18, −294.15] for hf00-Q. P blocking forces materialization and prevents fusion of the intermediate product, which does not undo the source change. For V, disabling the handler can affect more than one site. The [monitor table](../outputs/survey/summary/monitor.csv) links all 75 primary processes to samples. No other process was observed on the same GPU during those samples. Sampling cannot exclude contention between observations or shared CPU interference.

The [exploratory protocol](../outputs/survey/env/extra.txt) and [effects](../outputs/survey/summary/extra_effects.csv) keep the following evidence separate from the main estimates.

- The additional T5 experiment found a 20.52% increase in request time. The EfficientNet-B1 repeat found a 13.22% reduction, but its interaction interval crossed zero. Most of the absolute saving persisted when blocking was enabled. The model-level reduction cannot be attributed entirely to product inlining.
- A separate CaiT proj_w module run measured a 57.09% increase. This is a local CUDA-event measurement.
- [Changed shapes and blocked runs](../outputs/survey/summary/extra_checks.csv) passed the recorded output thresholds. The [additional four-image batch](../outputs/survey/summary/photos.csv) yielded no out-of-tolerance values or changed argmax decisions for the nine P cases. These checks were not a task-accuracy benchmark.
- The [training study](../outputs/survey/summary/training.csv) contains one step each for four checkpoints. ResNet-18 passed the original eager/compiled comparison. BERT-tiny and Pythia-70M had baseline gradient violations. For MobileNetV3-large, the four-way gate failed because Ae–Ac and Ae–Bc exceeded tolerance for outputs and gradients. Ae–Be and Ac–Bc passed. Disabling dropout in a separate diagnostic produced passing comparisons. The diagnostic does not replace the original outcome. See the regenerated `training_errors.csv` for violation counts by pair. No training speedup was established.

The regenerated `model_evidence.csv` maps every inference row to its baseline, optional variant, and optional timing path. See [cases.csv](../outputs/survey/summary/cases.csv) for the case gates and [source.csv](../outputs/survey/summary/source.csv) for patch locations. The original metadata and checksums identify the measured runs. Repeating them on another GPU can produce different compiler decisions and timings.
