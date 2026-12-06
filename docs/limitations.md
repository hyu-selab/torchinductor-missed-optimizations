# Interpretation and limits

**Selection.** The panel includes known cases, prior negatives, and related checkpoints. The sample was constrained by static compilation, memory, and available weights. A checkpoint, a code site, an FX occurrence, and a successful compiler event are different units. The number of occurrences is not a statistical sample size. The historical pilot search denominator could not be recovered.

**Detection.** Three syntactic screens cover a small portion of Inductor. An absent signature can indicate prior optimization, an unsupported spelling, or no opportunity. L1 includes structural reasoning from source and IR. Rejected guard calls were not observed at every occurrence. Model-specific patch mappings and manual review prevent any claim of general automatic synthesis. The original Swin residual had multiple consumers and no validated direct rewrite.

**Correctness.** Tolerances check particular outputs on finite sets of inputs. They do not guarantee task accuracy, identical bits, behavior for arbitrary shapes, equivalent training, or preservation of hooks and other Python effects. Baseline errors already occur for AlexNet and Falcon. Expanded inputs and training exposed additional failures. Most original tensors are unavailable, so archived error summaries cannot be independently reevaluated under a different tolerance.

**Causality.** An increase in events can coincide with other compiler changes. P changes the arithmetic implementation and may change library calls, memory traffic, and scheduling. The controls cannot identify all these effects separately. An off run is an intervention. It does not prove that a guard rejected a candidate during normal compilation.

**Statistics.** Five independent processes per timed panel case provide limited precision. A/A and recompiled-baseline controls expose variability without eliminating it. Some controls and residual transformations were exploratory. The simultaneous sensitivity analysis concerns the primary request family only. No sample-level outlier deletion was used. Report effect sizes and intervals alongside decisions. No model was replaced after a baseline failure.

**Portability.** Single-machine GPU measurements depend on compiler internals, driver, library heuristics, clock behavior, and traffic from other processes. Host preprocessing matters for requests. Manual replay is a separate deployment assumption. The archive cannot establish savings for other devices, input distributions, versions, serving queues, training regimes, or production request mixes.
