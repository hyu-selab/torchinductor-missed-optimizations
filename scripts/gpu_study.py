"""Run the archived inference protocol in a separate, resumable workspace."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback
import uuid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
from download_models import PANEL, IMAGES, fetch, prepare, select
from summarize_gpu import summarize

SURVEY = Path("outputs/survey")
CODE = SURVEY / "code"


def read(path):
    return json.loads(path.read_text())


def inventory(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def parse():
    single = sys.argv[1] == "single"
    parser = argparse.ArgumentParser(prog="scripts/run_experiment.sh" if single else "scripts/run_all.sh",
                                     description=__doc__)
    parser.add_argument("--model", required=single, action="append", help="Panel ID, full model name, or mobilebert.")
    parser.add_argument("--pattern", choices=list("QPV"), help="Only attempt this pattern if detected.")
    parser.add_argument("--gpu", type=int, default=0, help="Physical CUDA device index.")
    parser.add_argument("--output", type=Path, help="Fresh run directory. Defaults to runs/<timestamp>.")
    parser.add_argument("--smoke", action="store_true", help="One timing replicate. No confidence intervals.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages of the same run.")
    parser.add_argument("--offline", action="store_true", help="Use only previously verified local downloads.")
    parser.add_argument("--dry-run", action="store_true", help="List the selection without writing files or using CUDA.")
    if not single:
        parser.add_argument("--inference-only", action="store_true", help="Skip training and supplemental controls.")
    args = parser.parse_args(sys.argv[2:])
    if single and len(args.model) != 1:
        parser.error("Select one model or use run_all.sh.")
    if args.resume and not args.output:
        parser.error("--resume requires --output.")
    if args.gpu < 0:
        parser.error("Use a nonnegative GPU index.")
    try:
        args.keys = list(dict.fromkeys(map(select, args.model))) if args.model else list(PANEL)
    except ValueError as exc:
        parser.error(str(exc))
    args.controls = not (single or args.model or args.pattern or args.smoke or args.inference_only)
    args.output = (args.output or Path("runs") / dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    if args.output == REPO or args.output in REPO.parents or args.output.is_relative_to(REPO / "outputs"):
        parser.error("Choose a new run directory outside the archived outputs.")
    return args


def code_fingerprint():
    h = hashlib.sha256()
    for directory in (REPO / CODE, REPO / "benchmarks", REPO / SURVEY / "env/weights"):
        for f in sorted(directory.glob("*")):
            if f.is_file() and f.suffix in {".py", ".csv", ".json"}:
                h.update(f.name.encode())
                h.update(f.read_bytes())
    h.update(Path(__file__).read_bytes())
    h.update((REPO / "scripts/summarize_gpu.py").read_bytes())
    return h.hexdigest()


class Run:
    def __init__(self, args):
        self.args = args
        self.base = args.output
        self.study = self.base / SURVEY
        self.stamp = uuid.uuid4().hex[:12]
        self.logs = self.base / "logs" / self.stamp
        self.errors = []
        self.options = dict(models=args.keys, gpu=args.gpu, pattern=args.pattern, controls=args.controls,
                            timing_processes=1 if args.smoke else 5, code=code_fingerprint())
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                        CUDA_VISIBLE_DEVICES=str(args.gpu), TORCHINDUCTOR_COMPILE_THREADS="3",
                        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_OFFLINE="1")
        for name in ("SURVEY_CLAIMED", "EXTRA_OFF", "SEED_OFFSET", "PYTHONOPTIMIZE"):
            self.env.pop(name, None)
        for name, folder in (("HF_HOME", "hf"), ("TORCH_HOME", "torch"),
                             ("TORCHINDUCTOR_CACHE_DIR", "cache"), ("TRITON_CACHE_DIR", "triton")):
            self.env[name] = str(self.base / "work/survey" / folder)
        if self.env.get("PYTHONPATH"):
            self.env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in self.env["PYTHONPATH"].split(os.pathsep) if p)

    def initialize(self):
        marker = self.base / "run.json"
        if self.args.resume:
            if not marker.is_file() or read(marker) != self.options:
                raise ValueError("Run configuration or source changed. Use a fresh directory.")
        else:
            if any(p.name not in {"work", ".lock"} for p in self.base.iterdir()):
                raise FileExistsError("Select a new directory or pass --resume for the same run.")
            save(marker, self.options)
        self.logs.mkdir(parents=True)
        self.receipts = self.base / "completed"
        self.receipts.mkdir(exist_ok=True)
        for receipt in self.receipts.glob("*.json"):
            stored = read(receipt)
            if inventory(self.study / stored["path"]) != stored["hashes"]:
                raise ValueError(f"Completed data changed for {stored['path']}. Use a fresh directory.")
        (self.study / "env/weights").mkdir(parents=True, exist_ok=True)
        for src in [*(REPO / CODE).glob("*.py"), *(REPO / SURVEY / "env/weights").glob("*.json")]:
            dst = self.base / src.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                if dst.read_bytes() != src.read_bytes():
                    raise ValueError(f"Inconsistent run input {dst.name}.")
            else:
                shutil.copyfile(src, dst)
        check = """import torch, json, sys, platform, importlib.metadata as md
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device is available to this interpreter.")
print(json.dumps(dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
 commit=torch.version.git_version,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
 gpu=torch.cuda.get_device_name(0),packages={p:md.version(p) for p in ['transformers','torchvision','timm','triton','Pillow']})))"""
        runtime = json.loads(subprocess.check_output([sys.executable, "-B", "-c", check], cwd=self.base, env=self.env, text=True))
        original = self.base / "runtime.json"
        if original.exists() and read(original) != runtime:
            raise ValueError("Runtime changed. Use a fresh directory.")
        save(original, runtime)
        print("Runtime:", runtime, flush=True)

    def command(self, label, script, *values, **env):
        cmd = [sys.executable, "-B", str(CODE / script), *map(str, values)]
        print("Running", label, flush=True)
        with (self.logs / f"{label}.log").open("x") as log:
            subprocess.run(cmd, env={**self.env, **env}, cwd=self.base, stdout=log,
                           stderr=subprocess.STDOUT, check=True)

    def stage(self, relative, script, args, marker, states=None, **env):
        path = self.study / relative
        label = relative.replace("/", "_")
        def finished():
            f = path / marker
            if not f.is_file():
                return False
            try:
                return states is None or read(f).get("state") in states
            except json.JSONDecodeError:
                return False
        receipt = self.receipts / (label + ".json")
        if receipt.exists() and finished():
            print("Resuming after", label, flush=True)
            return
        if path.exists():
            failed = self.base / "incomplete" / self.stamp / relative
            failed.parent.mkdir(exist_ok=True, parents=True)
            path.rename(failed)
        self.command(label, script, *args, **env)
        if not finished():
            raise RuntimeError(f"Incomplete {label}. Inspect the runner log and record.")
        save(receipt, dict(path=relative, hashes=inventory(path)))

    def attempt(self, label, fn, *args):
        try:
            fn(*args)
        except Exception as exc:
            self.errors.append(dict(task=label, error=str(exc)))
            print(f"FAILED {label}: {exc}", file=sys.stderr, flush=True)
            with (self.logs / "failures.log").open("a") as log:
                traceback.print_exc(file=log)
            return False
        return True

    def baseline(self, key):
        prepare(key, self.base, self.args.offline)
        self.stage(f"raw/{key}", "run.py", [key, SURVEY / "raw" / key], "status.json", {"complete"})

    def variant(self, key, kind):
        case = f"{key}-{kind}"
        self.stage(f"variants/{case}", "variant.py", [key, kind, SURVEY / "variants" / case],
                   "result.json", {"unmapped", "complete"})
        result = read(self.study / "variants" / case / "result.json")
        print(case, result["state"], "net events", result.get("net_events"), "validation", result.get("correct"), flush=True)
        if result.get("l3") and result.get("correct"):
            for i in range(1, self.options["timing_processes"] + 1):
                folder = f"timing/{case}/{i}"
                self.stage(folder, "bench.py", [case, i, SURVEY / folder], "done")

    def controls(self):
        for key in ("tv00", "tv01", "hf04", "hf11"):
            self.attempt(f"train-{key}", self.stage, f"train/{key}", "train.py",
                         [key, SURVEY / "train" / key], "result.json", {"complete"})
        def extra(mode, key):
            self.stage(f"extra/{mode}-{key}", "extra.py", [mode, key], "result.json", {None})
        for mode, keys in (("dropout", ["tv00"]), ("off", ["tv00-P", "tv03-P", "hf00-Q", "hf02-V", "tv12-P"]),
                           ("shape", ["tv00-P", "tv03-P", "hf00-Q", "hf03-V", "hf10-V"]),
                           ("local", range(1, 6))):
            for key in keys:
                self.attempt(f"{mode}-{key}", extra, mode, key)
        def timed_control(name, case, i):
            folder = f"extra/{name}/{i}"
            self.stage(folder, "bench.py", [case, i, SURVEY / folder], "done",
                       EXTRA_OFF="1", SEED_OFFSET="100" if name == "b1" else "0")
        for name, case in (("t5", "hf02-V"), ("b1", "tv12-P")):
            for i in range(1, 6):
                self.attempt(f"{name}-{i}", timed_control, name, case, i)
        if all(self.attempt(row["relative_path"], fetch, row, self.base, self.args.offline) for row in IMAGES[1:]):
            for key in "tv12 tv00 tv03 tv04 tv06 timm02 timm08 timm09 timm10".split():
                self.attempt(f"photos-{key}", self.stage, f"extra/photos-{key}", "photos.py", [key], "result.json", {None})

    def report(self):
        rows = []
        for key in self.args.keys:
            path = self.study / "raw" / key / "status.json"
            if not (self.receipts / f"raw_{key}.json").is_file():
                continue
            data = read(path)
            counts = data.get("counts", {})
            base = dict(model=key, baseline=data["state"], baseline_checks=data.get("baseline"), counts=counts)
            for kind in [k for k, n in counts.items() if n and self.args.pattern in (None, k)] or [None]:
                row = dict(base, pattern=kind, replicates=[])
                rows.append(row)
                if not kind:
                    continue
                case = f"{key}-{kind}"
                f = self.study / "variants" / case / "result.json"
                if not (self.receipts / f"variants_{case}.json").is_file():
                    continue
                variant = read(f)
                row.update({k: variant.get(k) for k in ("state", "net_events", "l3", "correct")})
                for folder in sorted((self.study / "timing" / case).glob("*/done")):
                    if not (self.receipts / f"timing_{case}_{folder.parent.name}.json").is_file():
                        continue
                    times = [json.loads(line) for line in (folder.parent / "times.jsonl").read_text().splitlines()]
                    medians = {}
                    for mode, arm in sorted({(r["mode"], r["arm"]) for r in times}):
                        field = "wall_us" if mode == "request" else "event_us"
                        medians.setdefault(mode, {})[arm] = statistics.median(
                            r[field] for r in times if r["mode"] == mode and r["arm"] == arm)
                    row["replicates"].append(dict(rep=folder.parent.name, median_us=medians))
        if self.args.smoke and self.args.pattern:
            for row in rows:
                if not row["replicates"]:
                    self.errors.append(dict(task=row["model"], error="The selected smoke test did not reach timing."))
        save(self.base / "summary.json", dict(options=self.options, results=rows, errors=self.errors))
        if not self.errors:
            summarize(self.study, rows)

    def execute(self):
        self.initialize()
        monitor = None
        trace = self.study / "env" / f"monitor-{self.stamp}.jsonl"
        if shutil.which("nvidia-smi"):
            monitor = subprocess.Popen([sys.executable, "-B", str(CODE / "monitor.py"), str(trace)],
                                       cwd=self.base, env=self.env)
        try:
            for i, key in enumerate(self.args.keys, 1):
                print(f"[{i}/{len(self.args.keys)}] {key} {PANEL[key]['name']}", flush=True)
                if not self.attempt(key, self.baseline, key):
                    continue
                r = read(self.study / "raw" / key / "status.json")
                print("Eligible occurrences:", r["counts"], flush=True)
                for kind, count in r["counts"].items():
                    if count and self.args.pattern in (None, kind):
                        self.attempt(f"{key}-{kind}", self.variant, key, kind)
                    elif self.args.pattern == kind and not count:
                        print(f"No eligible {kind} occurrence for {key}.", flush=True)
            if self.args.controls and not self.errors:
                self.controls()
        finally:
            if monitor is not None:
                trace.with_suffix(".stop").touch()
                if monitor.wait():
                    print("GPU monitoring failed. See the monitoring output.", file=sys.stderr)
        if not self.args.smoke and not self.errors:
            self.attempt("statistics", self.command, "statistics", "stats.py")
        if self.args.controls and not self.errors:
            for script in ("extra_stats", "extra_work"):
                self.attempt(script, self.command, script, script + ".py")
        self.report()
        print("Results:", self.base / "summary.json")
        print("Logs:", self.logs)
        if self.errors:
            print(f"{len(self.errors)} incomplete stages. Inspect summary.json.", file=sys.stderr)
        return int(bool(self.errors))


def main():
    args = parse()
    run = Run(args)
    if args.dry_run:
        print(json.dumps(run.options, indent=2))
        return 0
    run.base.mkdir(parents=True, exist_ok=True)
    with (run.base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run.execute()


if __name__ == "__main__":
    sys.exit(main())
