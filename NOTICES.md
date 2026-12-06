# Rights and third-party notices

No general license has been selected for the original research code, documentation, and data. Public access does not imply permission for unrestricted copying, modification, or redistribution. Obtain permission from the rights holders for uses that require it. Third-party terms continue to apply to the corresponding material.

The package contains compiler source excerpts, function-level source comparisons, generated code, and trace annotations. The source excerpts and modified forms are identified by their original file and function, source metadata, and the [diff index](outputs/survey/summary/source.csv). The study's substitutions and export changes are documented in the [data dictionary](docs/data-dictionary.md). Source fragments in a patch or an execution trace retain their upstream copyright.

| Source | Included material and notices |
|---|---|
| PyTorch and TorchInductor | [BSD-style license](outputs/third_party/LICENSE-PyTorch), [compiler source excerpts](outputs/survey/env/compiler.txt), generated wrappers and IR |
| torchvision | [BSD license](outputs/third_party/LICENSE-torchvision), source comparisons and [SqueezeNet notice](outputs/followup/fire/source/LICENSE) |
| Hugging Face Transformers | [Apache License 2.0](outputs/third_party/LICENSE-Transformers), model method excerpts and comparisons |
| timm | [Apache License 2.0](outputs/third_party/LICENSE-timm), model method excerpts and comparisons |
| TinyStories pilot implementation | [Upstream license](outputs/followup/rope/source/LICENSE) alongside the pilot sources |

No model checkpoints, photos, Python environments, or compiler caches are distributed. The [download inventory](benchmarks/files.csv) and [image inventory](benchmarks/images.csv) point to external files. Check each model card, upstream repository, and image source for terms applicable to your use. The pilot issue examples require separate retrieval of their original source. See [pilot preparation](docs/pilot-reruns.md). No new rights in upstream works are granted by this repository.
