# Checkpoint inventory

[models.csv](models.csv) has one row per distinct checkpoint in the extended inference panel. The 20 torchvision, 15 timm, and 15 Transformers entries retain the original panel IDs and architecture assignments. The earlier experiments and four exploratory training runs have separate denominators.

- The three integer columns Q, P, and V count eligible occurrences. The JSON object in `transformations` distinguishes a completed rewrite, its net event count, L3, the output gate, and the number of complete whole-model timing processes. An empty object denotes no eligible signature. An unmapped case has no L3 or output verdict.
- `revision` is the Hub commit. For torchvision, the named weights enum and the SHA-256 of the exact file identify the version. There is no Hub revision for these entries. [files.csv](files.csv) also covers configuration files and the ConvBERT vocabulary. The three earlier local snapshots use the commits in [pinned.py](../outputs/survey/code/pinned.py). All 66 files have recorded SHA-256 digests. [images.csv](images.csv) gives sources and hashes for the main photograph and four additional images.
- `token_seed` governs generated token IDs. The primary image has no random seed. In the variant checks, 0 designates the original input. The other two seeds produce fresh inputs. For encoder-decoder checkpoints, the decoder receives the first 16 input tokens.
- The downloader accepts the ID or the full name. The aliases are `mobilebert`, `falcon-rw-1b`, `convbert-small`, and `mobilenetv3-small`. Model weights and images are obtained from their respective providers and remain subject to the providers' terms. All archived sources were public when used. If a provider restricts access, obtain permission there and place the authorized files at the paths in the CSV under your own run directory. An unavailable or changed file fails verification. No alternative checkpoint is substituted.

From the repository root, regenerate the index or prepare a run directory with a verified checkpoint. Only the last two commands involve the downloader. The offline check does not contact the network.

```bash
python3 -B benchmarks/make_manifest.py
cmp benchmarks/models.csv build/manifest/models.csv
cmp benchmarks/files.csv build/manifest/files.csv
python3 -B benchmarks/download_models.py --model hf00 --output runs/mobile
python3 -B benchmarks/download_models.py --model hf00 --output runs/mobile --offline
```

Use `--all` instead of `--model hf00` to stage every checkpoint and all five images. The [GPU runner](../docs/gpu.md) can populate a fresh directory automatically.
