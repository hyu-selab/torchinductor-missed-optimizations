# Experimental protocol

## Population and unit of analysis

The [panel](../benchmarks/models.csv) is a purposive sample of public pretrained checkpoints. It includes small and medium models, previously studied models, known negatives, and related architectures. The selection favored feasible static FP32 compilation. The first 12 checkpoints served as a technical check before the other 38. No substitutions were made for unsuccessful attempts. The 20 torchvision, 15 timm, and 15 Transformers entries represent 50 checkpoints. Related checkpoints and repeated layers are correlated.

The [initial protocol](../outputs/survey/env/protocol.txt) and [timing addendum](../outputs/survey/env/performance-addendum.txt) preserve the change from a priority subset to all executable cases meeting L3 and L4. Two V residual rewrites extend the original bias-only plan. See the separate [exploratory protocol](../outputs/survey/env/extra.txt). The pilot projects used other input shapes, selection rules, scopes, and controls. Never pool them with the panel.

## From a candidate to a request-time decision

| Level | Evidence required in the extended inference study |
|---|---|
| L0 | An eligible Q, P, or V structure survives in the original transformed FX graph. Q is counted only under freezing. |
| L1 | An identified structural obstruction consistent with the installed implementation. This is a structural diagnosis. The study did not log a rejecting guard at each site. |
| L2 | A concrete rewrite is mapped to modules. The target selection includes model-specific rules. |
| L3 | The instrumented event count increases and the target signature count falls. P additionally requires a Pointwise product at the recorded B reductions. Inspect the IR and generated code alongside the event log. |
| L4 | L3 plus successful full-output checks under every specified pairing and input. |
| L5 | L4 plus a qualifying reduction in the synchronized local request experiment below. |

Counts are cumulative. A checkpoint counts once at a level if any of its cases reaches that level. Each checkpoint and signature combination is one case. A case can involve multiple source locations, modules, or FX occurrences. The [funnel](../outputs/survey/summary/funnel.csv) counts original occurrences and net events belonging to cases that reach each level. Entries in early rows of its net-events column describe the eventual outcomes for that subset. They do not imply that the events happened at detection. See [signature definitions and examples](optimization-patterns.md).

## Inputs and numerical validation

The [loader](../outputs/survey/code/models.py) applies the checkpoint-specific evaluation transform to an in-memory RGB image for vision. The primary batch has one image. For language models it draws a 2 × 32 int64 tensor with CPU generator seed 203, token IDs in [4, vocabulary size), and no tokenization. The encoder uses an all-ones mask. The encoder-decoder receives the first 16 tokens as decoder input. Caching is disabled for decoders. The tested outputs are the classifier output, encoder hidden states, both MobileBERT pretraining outputs, decoder logits, or encoder-decoder last hidden states, as selected by Whole.forward. A complete forward here ends at the wrapper's selected outputs. It excludes autoregressive generation and training.

The [baseline](../outputs/survey/code/run.py) compares original eager and original compiled outputs on the primary input. The [variant runner](../outputs/survey/code/variant.py) repeats the comparison and tests all four pairings Ae–Be, Ae–Ac, Ae–Bc, and Ac–Bc. A is original, B is rewritten, e is eager, and c is compiled. The three inputs use the primary batch (label 0) and CUDA generator seeds 7 and 37 for standard-normal images or legal random IDs. Both programs share the original parameters and buffers. Every paired output must have the same structure, shape, and FP32 dtype. For pair (a,b), the elementwise test is |b − a| ≤ 0.0005 + 0.0001 × |a|. Any nonfinite element fails independently. The archive records maximum absolute differences on finite pairs, violation counts, bit mismatches, and element counts. It does not store all logits. The CPU path checks these records without reconstructing the individual output tensors. The pilot comparison order and NaN rules differ.

## Timing

The [timing runner](../outputs/survey/code/bench.py) uses five fresh processes per promoted case. Each uses a random generator seeded with 7291 plus the repetition number, with a separate offset for selected follow-ups. Initial compilation and synchronization are timed separately. A is the original callable, B is the rewrite, P in timing files is an independently compiled original with its method rebound (A′), and AA reuses A. P in a case ID instead denotes a convolution rewrite. Aoff and Boff apply the intervention only during compilation. Instrumented discovery runs are separate from timing.

After 15 warm-up forwards per compiled arm, the runner captures a CUDA graph, replays it, and checks the output. Each mode has five additional warm-up rounds. The runner shuffles the modes, shuffles arm order, and rotates the order through every position in each of three cycles. The interval starts after synchronization. Each recorded block averages three requests or six complete forwards. Local measurements use two cycles of 32 calls per block and six blocks per label. There is no independent local measurement for the two residual rewrites.

| Mode | Boundary and primary clock |
|---|---|
| request | Host clock. Start with a decoded in-memory image or CPU token IDs, transform or clone, transfer to the GPU, execute the complete model, copy all selected outputs to the CPU, compute argmax, and synchronize. Disk access, decoding, tokenization, compilation, network, and queueing are excluded. |
| ordinary | Device-resident inputs. CUDA events measure stream elapsed time for standard compiled calls, including possible submission gaps. |
| replay | CUDA events around manual CUDA Graph replay. Automatic graph capture was disabled. |
| local | CUDA events for the first changed submodule or pair in isolation, with input captured from the original model. |
| *_wall | Host time for the corresponding forward or local block through synchronization. |

The process median is the independent timing unit. For each process calculate x = log(A/B) using the two medians. Report 100 × (1 − exp(−mean(x))) and transform both endpoints of a two-sided Student t interval with four degrees of freedom in the same way. Positive percentages indicate shorter execution. Arithmetic averages of process medians in microseconds use a different scale. No block is trimmed on the basis of its speed. Throughput uses total requests divided by total time. It is a separate estimand.

For a reduction, the lower confidence bounds against both A and A′ must be positive and the estimated reduction against A must exceed both 1% and the absolute AA discrepancy. Increases use the symmetric criterion. Other measured cases are inconclusive. The sensitivity analysis divides the two-sided error budget by twice the number of qualified cases (30 primary contrasts). This does not correct for model selection, every exploratory comparison, or every alternative endpoint. For the intervention analysis, compute (A − B) − (Aoff − Boff) in microseconds within each repetition. P forces product materialization and prevents fusion. V blocks both operand orders across the graph. These interventions may change other compiler decisions.

## Additional evidence

The [training program](../outputs/survey/code/train.py) runs one forward, backward pass, and SGD update at learning rate 0.0001 with seed 884 and freezing disabled. It compares outputs, gradients, updated parameters, and buffers. It uses image labels, a diagnostic hidden-state objective, or shifted token cross-entropy, depending on the model. The training subset and the dropout-disabled diagnostic have separate denominators. The archived tv00 phrase about a failed four-way check refers to the joint decision. Ae–Be and Ac–Bc passed, and Ae–Ac and Ae–Bc failed. The historical training rows in aggregate.py encode case-specific descriptions. Use the raw comparisons and the independent training table for verification.

The supplement includes alternative shapes, four additional photographs per P model, off traces, the isolated CaiT projection, and independent post hoc 2 × 2 measurements for T5 and EfficientNet-B1. No supplementary result changes the primary classification. The monitor sampled clocks, temperature, power, memory, utilization, and compute-process activity approximately every three seconds. All 75 primary timing processes were sampled. No concurrent process was seen on their devices during those samples. Short overlaps, CPU contention, clock variation, and shared caches remain possible.
