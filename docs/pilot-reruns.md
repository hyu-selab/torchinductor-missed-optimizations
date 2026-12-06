# Pilot GPU reruns and provenance

For CPU verification use [the pilot analysis](preliminary.md). The commands below describe separate, expensive CUDA experiments. They use the historical entry points and are not a claim that all of the GPU runs have been repeated on a fresh system. Use the pinned PyTorch Git commit. The probes patch internal interfaces whose names and semantics can change across builds.

## Workspace and environment

The historical host ran Ubuntu 26.04.1 on x86-64 with four NVIDIA RTX PRO 4500 Blackwell devices, driver 595.99.02, system toolkit 13.0, PyTorch CUDA runtime 13.2, cuDNN 9.26, Triton 3.9.0 and Python 3.14.4. See [runtime and defaults](../outputs/environment/runtime.json), [initial GPU state](../outputs/environment/gpu-initial.csv), [packages](../outputs/environment/requirements.txt), and [model dependencies](../outputs/model/source/model-deps.lock). The main operator and Falcon used GPU 0, appendix probes used GPU 1, the first MobileBERT model used GPU 2, and issue blocks used GPU 3. Follow-up primary runs used indices 0, 1, and 2 for MobileBERT, MobileNet, and ConvBERT, respectively. The batch-4 test and supplementary screens also used GPU 3. Each individual experiment uses one GPU. Select an idle device and run the following sections sequentially.

Start in the repository root. Use a separate directory with enough space for checkpoints, compiler caches, and results. The launchers expect a particular relative layout. The commands create that layout in a scratch directory. Do not run the original drivers against the archived output locations in your checkout.

```bash
bash scripts/setup.sh --gpu
export GPU=0
R="$PWD"
W="$(mktemp -d)"
echo "$W"
mkdir -p "$W/outputs" "$W/work" "$W/new"
for d in environment experiment1 cases2 falcon model followup; do
  cp -a "$R/outputs/$d" "$W/outputs/"
done
ln -s "$R/.venv-gpu" "$W/work/venv"
cd "$W"
export PYTHON="$W/work/venv/bin/python"
export CUDA_VISIBLE_DEVICES="$GPU" MODEL_GPU="$GPU" FALCON_GPU="$GPU"
export TORCHINDUCTOR_CACHE_DIR="$W/work/pilot-cache" TRITON_CACHE_DIR="$W/work/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1
```

The original shell preparation scripts also invoke the host's `python3 -m pip`. Use CPython 3.14 for that command and the virtual environment. The published package contains neither model weights nor a Python installation. Downloads require HTTPS access to the official model hosts and GitHub. Review each upstream license before downloading. If a checksum changes, stop and investigate the revision.

## Operator and issue blocks

```bash
D="$W/new/linear/raw"
mkdir -p "$D"
"$PYTHON" outputs/experiment1/trace_case.py --out "$D/trace"
"$PYTHON" outputs/experiment1/run.py verify --output "$D/correctness.jsonl"
RAW="$D" bash outputs/experiment1/run_timing.sh
RAW="$D/prequeue" bash outputs/experiment1/run_prequeue.sh
RAW="$D/appendix" bash outputs/experiment1/run_appendix.sh
"$PYTHON" outputs/experiment1/trace_case.py --appendix --shape 2 197 192 576 --out "$D/appendix/trace"
RAW="$D/appendix/prequeue" bash outputs/experiment1/run_prequeue.sh --appendix
python3 outputs/experiment1/analyze.py "$D"
STOCK_OUT="$W/new/stock" bash outputs/experiment1/stock-check/run.sh

mkdir new/blocks
cp outputs/cases2/*.py outputs/cases2/*.sh outputs/cases2/protocol.json new/blocks/
python3 new/blocks/fetch_blocks.py
export CASES_CACHE="$W/work/blocks"
bash new/blocks/run_all.sh
bash new/blocks/run_ablation.sh
python3 new/blocks/summarize.py
```

The stock check compares ordinary generated code against the archived appendix trace. The original CPU tensor file did not accompany the CPU report, so the GPU appendix run fixes the generation sequence and records its own input digests. The issue-block fetcher extracts two class definitions from the public PyTorch issue API and writes blocks.py only if its SHA-256 matches the historical source. Rate limiting, issue edits, or removal may prevent a new GPU run. The offline analysis does not fetch these sources.

## Transformers

```bash
bash outputs/model/prepare.sh
MODEL_OUT=new/head bash outputs/model/launch.sh
python3 outputs/model/summarize.py --runs new/head --output new/head-summary
SENSITIVITY_OUT=new/shared bash outputs/model/sensitivity/run.sh
python3 outputs/model/sensitivity/summarize.py --runs new/shared --output new/shared-summary
bash outputs/falcon/prepare.sh
FALCON_RESULTS=new/falcon bash outputs/falcon/launch.sh
python3 outputs/falcon/summarize.py --root new/falcon --out new/falcon-summary.json

M=new/mobile
mkdir -p "$M"
bash outputs/followup/mobile/run.sh on trace --out "$M/qk-trace" --arms A all
bash outputs/followup/mobile/run.sh on screen --out "$M/qk-screen"
OUT="$M" bash outputs/followup/mobile/launch.sh
python3 outputs/followup/mobile/summarize.py --runs "$M" --out new/mobile-summary
bash outputs/followup/mobile/embeddings.sh --out new/embeddings
bash outputs/followup/mobile/native.sh on screen --out new/native-screen
bash outputs/followup/attention/prepare.sh
bash outputs/followup/attention/reproduce.sh new/convbert
```

The automatic-capture gate is `python3 outputs/followup/mobile/native_gate.py new/native-screen`. A nonzero exit indicates failure to meet the screen criteria or an execution error. Check promotion.json and the log. The original run did not qualify. The MobileBERT launcher binds qk_sep to selected modules. The archived actual.patch has missing addition markers. [forward.diff](../outputs/followup/mobile/source/forward.diff) reconstructs the bound function as a class method for inspection. Use the launcher to preserve the experimental scope.

## Vision and TinyStories

```bash
bash outputs/followup/vision/prepare.sh
source work/vision-follow/env.sh
export CUDA_VISIBLE_DEVICES="$GPU"
v=outputs/followup/vision
for model in shuffle se linear; do
  "$PYTHON" "$v/run.py" screen --model "$model" --out "new/screen-$model"
done
"$PYTHON" "$v/run.py" trace --model shuffle --arms A,B --out new/trace-shuffle
"$PYTHON" "$v/run.py" trace --model se --arms A,B,A-off,B-off --out new/trace-se
mkdir new/vision new/vision-summary
for rep in 101 102 103 104 105 106 107 108 109; do
  "$PYTHON" "$v/run.py" final --model se --arms A,S,B,P,A-off,B-off --batch 1 --blocks 21 --rep "$rep" --out "new/vision/confirm-$rep"
done
python3 "$v/summarize.py" --data new/vision --out new/vision-summary
"$PYTHON" "$v/stress/check.py" --out new/vision-stress
OUT=new/vision-b4 bash outputs/followup/vision_batch4/launch.sh
bash outputs/followup/prepare_negative_models.sh
OUT=new/fire bash outputs/followup/fire/launch.sh
OUT=new/rope bash outputs/followup/rope/launch.sh
```

SqueezeNet uses the archived torchvision v0.25.0 class definitions. The fresh vision tests use torchvision 0.29.2. TinyStories uses the archived llama2.c code at commit 350e04fe35433e6d2941dce5a1f53308f87058eb. The supplied token IDs are sufficient for the runs. Regenerating them separately with make_inputs.py requires sentencepiece 0.2.3. The [vision input hashes](../outputs/followup/vision/source/input-sha256.txt) cover the dog image, four additional images and both larger vision checkpoints. The dog URL follows an upstream branch, so a future change will fail verification.

## Public-data transformations

- [Provenance](../outputs/preliminary-provenance.csv) maps each retained historical file to its SHA-256 before publication processing. The relative path is under outputs. The public integrity manifest is the authority for distributed bytes. The historical hash files in source directories may refer to upstream files or to the original private layout.
- Paths in generated code, traces, and logs use /artifact and generic user labels. Hostnames and physical GPU UUIDs were replaced with stand-ins and stable device indices. Compressed traces were repacked without original filenames. Event times, process labels, input seeds, failure records, and pass decisions are preserved. Treat generated wrappers and FX dumps as records. Their absolute paths are intentionally nonfunctional.
- JSON output writing in the block summarizer was inlined to avoid importing PyTorch for analysis. The fixed-sentence MobileBERT lookup uses [only the English token IDs actually needed](../outputs/followup/mobile/source/token-ids.json) from the original vocabulary. The [checkpoint manifest](../outputs/followup/mobile/source/manifest.json) records the full vocabulary digest. Tests using random IDs are unchanged.
- Public issue discussions and reproducer files are not bundled. [fetch_blocks.py](../outputs/cases2/fetch_blocks.py) reconstructs the exact original file. The SqueezeNet preparation script now downloads the official photograph and checks its hash and both generated input arrays. No photographs, model weights, or serialized Python objects are distributed. The MobileNet stress logits were converted to [CSV](../outputs/followup/vision/stress/observed/logits.csv), preserving the original FP32 bits in hexadecimal.
- Korean reports and plotting templates were replaced by the English descriptions and generated result tables. The dated plans for the operator and prediction-head sensitivity studies are translated in their respective directories. The two language-independent follow-up aggregators remain unchanged. The case-specific GPU scripts and snapshots retain upstream copyright notices. See [PyTorch](../outputs/third_party/LICENSE-PyTorch), [Transformers](../outputs/third_party/LICENSE-Transformers), [torchvision](../outputs/third_party/LICENSE-torchvision), [SqueezeNet](../outputs/followup/fire/source/LICENSE), and [llama2.c](../outputs/followup/rope/source/LICENSE). These notices cover their respective third-party materials.
