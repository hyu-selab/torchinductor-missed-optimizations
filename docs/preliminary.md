# Operator tests and seven pretrained models

The pilot studies tested specific, manually selected rewrites. They preceded the [50-checkpoint study](../README.md) and use their own inputs, timing protocols, selection rules, and denominators. In particular, the two MobileBERT experiments change different parts of the model. None of these measurements belongs in the 50-model totals.

## Verify the pilot results on a CPU

From the repository root, run `python3 -B analysis/preliminary.py`. It requires Python 3.11 or later, the standard library, and about 200 MB of temporary space. No weights, network service, CUDA libraries, or GPU are needed. The [driver](../analysis/preliminary.py) stages the studies in a temporary directory, removes each target report before running the corresponding analysis, compares the result to the archived report, and writes the recomputed files under `build/preliminary/`. Leave Python assertions enabled. The ten pipelines check 29 reports, including confidence intervals, process medians, numerical checks, and compiler observations. The comparison ignores the regenerated vision-report timestamp and allows floating-point differences of 2×10⁻¹¹ relative or 10⁻¹⁰ absolute. It fails on a missing input or a discrepancy.

A second calculation reads event blocks directly, independently of the original estimators. It writes `effects.csv` and checks ten cells against [two-decimal fixtures](../results/expected/preliminary.csv). The original pilot articles used slightly different precision for critical values. Across studies, positive percentages denote shorter times. The separate [screen fixture](../results/expected/preliminary_screens.csv) preserves 18 one-process comparisons. The driver writes all screen arms to `screens.csv` and checks the published medians and the percentages compatible with their rounding in `screen_rounding.csv`. For example, the historical ShuffleNetV2 all-site screen reported −0.4535% from rounded times. Full-precision medians give −0.45453%. This small difference does not change the interpretation.

`validation.csv` and `failures.csv` index explicit tolerance flags and their record numbers in the JSONL files or the checks.json arrays. A row can represent a repeated comparison, one output of a pair, or one control. The archived statistics do not generally contain full output tensors. This analysis checks what the runs recorded. It cannot rerun a numerical comparison at arbitrary new tolerances from summary statistics.

## What changed and how to trace the results

Each path below is relative to [outputs](../outputs/). A refers to the original program and B to the modified program. Except where a different scope is stated, the timed region is a steady-state forward pass over resident inputs. It excludes compilation, input generation, transfers, and application-level request handling.

| Study and evidence | Transformation, scope, and outcome |
|---|---|
| [Linear operator](../outputs/experiment1/run.py) · [trace](../outputs/experiment1/raw/trace/) · [analysis](../outputs/experiment1/analyze.py) | A computes a 3D matrix product and adds bias. B flattens the input and adds bias before restoring the output shape. C calls functional.linear. The post-grad addmm pattern can match the direct mm → add in B. The main (2,197,192,576) event-time reduction was 1.58%. The CPU-seeded appendix condition gave 1.39%. A separate prequeued sensitivity test gave 10.08% and 11.14% respectively. See [all shapes](../outputs/experiment1/summary/time.json). |
| [Activation and rotary-attention blocks](../outputs/cases2/protocol.json) · [probes](../outputs/cases2/raw/) · [analysis](../outputs/cases2/summarize.py) | Two isolated issue examples. Replace where with ReLU on the active branch or replace real-pair RoPE with signed rotation and broadcast products. Activation direct/replay reductions were 3.73%/2.53%, RoPE 4.27%/1.76%. Forced materialization of the batch-normalization output or completed Q and K provides a separate control. NaN in the active branch invalidates general where/ReLU equivalence. |
| [MobileBERT prediction head](../outputs/model/source/head.patch) · [runs](../outputs/model/runs/) · [analysis](../outputs/model/summarize.py) | Move the MLM decoder reshape after bias addition. The isolated head improved 2.19%, while the full 24-layer model took 2.91% longer. Both are ordinary calls. The [shared-storage sensitivity study](../outputs/model/sensitivity/protocol.txt) found −1.16% ordinary and −0.008% replay. |
| [Falcon-RW-1B](../outputs/falcon/run.py) · [QKV trace](../outputs/falcon/raw/qkv-trace-0-32/) · [analysis](../outputs/falcon/summarize.py) | Only the first QKV projection changes. At batch 2, length 32, A has mm → reshape → add. Its two add-pattern attempts failed structurally at the bias and reshape, respectively. No additional guard ran. B passes is_valid_addmm_fusion and rewrites to addmm → reshape. The module goes from two kernels to one but slows down. A duplicate baseline also differed by 0.57% in the full model. The 48.27% increase belongs to the isolated module. |
| [MobileBERT Q/K](../outputs/followup/mobile/run.py) · [rule events](../outputs/followup/mobile/runs/qk-trace/match.jsonl) · [analysis](../outputs/followup/mobile/summarize.py) | Express the two Linear calls as separate mm and bias expressions in all 24 layers. Under freezing, matmul_fuse_pattern_two combines shared-input products. The count rises from 0 to 24. Both full models launched 907 kernels. A's two addmm nodes differ from the required mm roots. The original log does not establish individual structural attempts. In the separate [off trace](../outputs/followup/mobile/runs/qk-trace-off-0-64/match.jsonl), 48 successful checks were vetoed across 24 unordered pairs. |
| [MobileNetV3-small](../outputs/followup/vision/run.py) · [intervention](../outputs/followup/vision/ablation.py) · [analysis](../outputs/followup/vision/summarize.py) | Rewrite both pooled 1×1 convolutions at each of nine squeeze-and-excitation sites as products and sums. The graph allows inlining into reductions. The off arm realizes the products and prevents refusion. Kernel counts for A/B/A-off/B-off were 123/114/123/132. The batch-1 replay saving remained 25.31% with the boundary forced, so only part of the 28.46% saving can be attributed to this mechanism. A separate linear alternative remained a screen. The [batch-4 study](../outputs/followup/vision_batch4/protocol.txt) repeats one image four times. |
| [ConvBERT-small](../outputs/followup/attention/run.py) · [targeted trace](../outputs/followup/attention/raw/target-trace/) · [analysis](../outputs/followup/attention/analyze.py) | Replace small batched products by multiply and sum in 12 attention layers, allowing window loads to inline. The separate view alternative regressed in screening. The main seven processes force the packed window at its producer for the off condition. A further five-process cohort intervenes at the consumer. Both [reports](../outputs/followup/attention/) remain separate. |
| [ShuffleNetV2](../outputs/followup/vision/source/shufflenet.patch) · [screen](../outputs/followup/vision/data/screen1/) | Replace concatenate, transpose and reshape by stacking branches and flattening. No new lowering benefit was established. Kernel counts were 131/131. The 16-site replay median increased 0.45%. |
| [SqueezeNet 1.1](../outputs/followup/fire/source/change.diff) · [screen](../outputs/followup/fire/raw/) | Move two branch ReLUs after concatenation at one or eight Fire sites. The eight-site replay median increased 0.44%. |
| [TinyStories 15M](../outputs/followup/rope/source/change.diff) · [screen](../outputs/followup/rope/raw/) | Pack signed rotations before the products in the interleaved real-pair RoPE implementation. The six-site replay median increased 0.05%. See the [screen analysis](../outputs/followup/analyze_supplement.py) for both this model and SqueezeNet. |

The last three are complete-model screens with one timing process each. No process-level confidence interval is available. One-site variants also run the complete model. The MobileBERT automatic CUDA Graph screen improved 1.32%, below the 4.77% control difference, and did not advance. It is separate from manual capture and replay.

[Source-only screening](../outputs/model/screening/sources.json) included timm ViT-Tiny (native QKV Linear), the stock ShuffleNet ReLU, Llama rotate-half, and Falcon variants. Of 18 selected Falcon configurations, two were inaccessible and three of the 16 accessible ones enabled bias. Only RW-1B proceeded to this Falcon measurement. Its ALiBi configuration does not test RoPE. Swin shifted-window attention was screened out under the FP32 SDPA conditions. The [issue and pull-request index](../outputs/cases2/public/sources.json) gives upstream references. The vLLM change was contextual evidence only.

## Confirmatory results

Event times are in microseconds per batch. Brackets give unadjusted two-sided 95% Student t intervals for percentage reductions. Full-model outputs were the prediction and sentence-relationship logits for MobileBERT, all vocabulary logits for Falcon, encoder states for ConvBERT, and classification logits for MobileNet.

| Model and scope | Mode | Processes | A → B | Reduction % [95% interval] |
|---|---|---:|---:|---:|
| MobileBERT Q/K, 2 × 64 | Ordinary | 7 | 5968.72 → 6290.64 | −5.39 [−6.01, −4.79] |
| Same | Replay | 7 | 2598.92 → 2463.99 | 5.19 [5.01, 5.37] |
| MobileNetV3-small, 1 × 224² | Ordinary | 9 | 1064.87 → 949.06 | 10.87 [10.08, 11.66] |
| Same | Replay | 9 | 393.37 → 281.42 | 28.46 [28.42, 28.50] |
| MobileNetV3-small, 4 × 224² | Ordinary | 7 | 1054.46 → 943.55 | 10.52 [9.50, 11.53] |
| Same | Replay | 7 | 455.90 → 331.47 | 27.29 [27.24, 27.35] |
| ConvBERT-small, 4 × 128 | Ordinary | 7 | 2975.41 → 2978.36 | −0.11 [−0.66, 0.45] |
| Same | Replay | 7 | 1332.82 → 1289.61 | 3.24 [3.20, 3.28] |
| Falcon first QKV, 2 × 32 | Ordinary | 5 | 85.66 → 127.01 | −48.27 [−49.57, −46.98] |
| Falcon full model, 2 × 32 | Ordinary | 5 | 11383.32 → 11494.38 | −0.98 [−1.29, −0.66] |

[Follow-up contrasts](../outputs/followup/combined-summary.csv) and [Falcon results](../outputs/falcon/summary.json) preserve controls, host times, and uncertainty. Within each process, take the median of block averages per arm. Average these medians for the absolute times. For paired times A and B, estimate 100 × (1 − exp(mean(log(B/A)))) and transform the log-scale interval with reversed endpoints. The earlier prediction-head study and its shared-storage control instead average per-process percentage changes. No pilot-wide multiple-comparison adjustment or outlier removal was applied. Noise controls include duplicate calls of the same compiled object (AA), separately compiled originals with matched bindings (P or Aprime), and on/off comparisons. The interaction is (A − B)on − (A − B)off. Replay reduces host submission gaps. CUDA events measure stream elapsed time, which can include such gaps during ordinary invocation. Host times include synchronization. Single profiler runs are diagnostic.

| Timing protocol | Preparation and blocks per arm |
|---|---|
| Linear operator | Nine processes, at least 80 warm-ups, 24 blocks × 48 calls. Prequeued variant uses 12 calls and checks whether submission completed before the start event. |
| Issue blocks | Five processes, 18 shuffled blocks × 24 calls. Captured ablations use 22 blocks. |
| Prediction head | Five processes, 30 warm-ups, 20 shuffled blocks × 20 head calls or six full passes. |
| Falcon | Five processes, 40 module or ten full warm-ups, ten balanced blocks × 24 module calls or two full passes. |
| MobileBERT Q/K | Seven fresh pairs of on/off processes, 20 warm-ups before capture and ten per mode, 18 shuffled blocks × six calls. |
| MobileNetV3 | Nine or seven processes, 30 warm-ups before capture and 20 per mode, 21 balanced blocks × eight calls. |
| ConvBERT | Seven primary processes, 25 warm-ups before capture and 15 per mode, four balanced rotations over the label set × six calls per cell. |

### Numerical limits

Read the case protocols and comparison code for the exact operand order. Most pretrained-model checks require matching shape and dtype and use FP32 allclose with absolute tolerance 0.0005, relative tolerance 0.0001 and equal_nan enabled. The usual comparisons pair original eager with modified eager, original eager with each compiled program, and original compiled with modified compiled. Tolerance is asymmetric. The linear operator uses 0.0001 absolute and 0.00001 relative. Its [appendix](../outputs/experiment1/protocol-supplement.txt) also checks the reverse allocation of those tolerances. The issue blocks use 0.00001 absolute and 0.0001 relative. Bit differences, relative error near zero, and nonfinite values require separate interpretation.

| Evidence group | Recorded comparison rows | Failed |
|---|---:|---:|
| Linear, including stock controls | 746 | 21 on large inputs |
| Issue blocks | 264 | 6 active-branch NaN tests and 4 high-amplitude rotary-attention comparisons |
| MobileBERT prediction head and sensitivity | 192 + 120 | 0 |
| Falcon | 158 | 28 full-model eager versus compiled comparisons, including timing input 101 |
| MobileBERT Q/K | 706 | 10 synthetic embedding comparisons |
| ConvBERT | 590 | 4 continuous-input comparisons at scale 10²⁰ |
| Vision, including ShuffleNet and batch-1 MobileNet | 3260 | 2 MobileNet stress comparisons at scale 100 |
| MobileNet batch 4 | 2226 | 0 |
| SqueezeNet and TinyStories | 116 each | 0 |

For MobileBERT Q/K, all 360 primary integer-ID comparisons passed. Separate 10²⁰-scale embeddings produced all-NaN results despite matching masks. Original eager versus original compiled also failed in several stress tests. Do not assign all failures to the source edit. None of these checks establishes equivalence across unseen inputs, training, dtypes, or environments.

See [pilot GPU reruns and provenance](pilot-reruns.md) for the original entry points, checkpoint preparation, and public-file normalization.
