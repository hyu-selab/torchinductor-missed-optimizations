"""Rebuild the pilot studies in isolation and check published numerical fixtures."""
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs"
BUILD = ROOT / "build/preliminary"
FIXTURE = ROOT / "results/expected/preliminary.csv"
# Each driver writes its own reports beside its inputs. Stage a private copy of
# those inputs and remove every expected report before running the drivers.
JOBS = {
    "experiment1/analyze.py": ["summary/time.json", "summary/accuracy-general.csv", "summary/accuracy-appendix.csv"],
    "cases2/summarize.py": ["summary.json"],
    "model/summarize.py": ["correctness-summary.json", "timing-summary.json", "trace-summary.json", "process-medians.csv"],
    "model/sensitivity/summarize.py": ["summary.json", "profile-summary.json", "process-medians.csv"],
    "falcon/summarize.py": ["summary.json"],
    "followup/analyze_primary.py": ["combined-summary.csv", "combined-summary.json"],
    "followup/analyze_supplement.py": ["fire/screen-summary.json", "rope/screen-summary.json", "vision_batch4/summary.json"],
    "followup/attention/analyze.py": ["final-summary.json", "consumer-final-summary.json", "screen.csv", "correctness.csv", "kernel-summary.csv"],
    "followup/mobile/summarize.py": ["estimates.json", "profile-summary.json", "storage-summary.json", "correctness-summary.json", "process-medians.csv"],
    "followup/vision/summarize.py": ["per-process.csv", "primary.json"],
}

def check(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{path}: different keys {a.keys() ^ b.keys()}")
        for k in a:
            check(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{path}: {len(a)} vs {len(b)} entries")
        for i, (x, y) in enumerate(zip(a, b)):
            check(x, y, f"{path}[{i}]")
    elif a != b:
        try:
            if math.isclose(float(a), float(b), rel_tol=2e-11, abs_tol=1e-10):
                return
        except (TypeError, ValueError):
            pass
        raise ValueError(f"{path}: expected {str(a)[:120]}, computed {str(b)[:120]}")

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def compare(path, new):
    def read(f):
        if path.suffix == ".json":
            d = json.loads(f.read_text())
            if path.name == "primary.json":
                d.pop("completed_utc")
            return d
        with f.open(newline="") as h:
            return list(csv.reader(h))
    check(read(SOURCE / path), read(new), str(path))
    out = BUILD / path
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new, out)

def rebuild():
    env = {k:v for k,v in os.environ.items() if k not in {"ATTENTION_RESULT_DIR", "ATTENTION_RAW_DIR"}}
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(prefix="pilot-") as name:
        sandbox = Path(name)
        for folder in ("experiment1", "cases2", "model", "falcon", "followup"):
            shutil.copytree(SOURCE / folder, sandbox / folder)
        for script, names in JOBS.items():
            targets = [Path(script).parent / file for file in names]
            for path in targets:
                (sandbox / path).unlink()
            subprocess.run([sys.executable, "-B", script], check=True, cwd=sandbox, env=env, stdout=subprocess.DEVNULL)
            for path in targets:
                compare(path, sandbox / path)
            print(f"Pilot: {script} matched {len(names)} archived tables.")

def independent():
    # This second implementation reads primary event blocks directly. It does
    # not import the investigators' aggregation code or its computed tables.
    cases = [
        ("MobileBERT-QK", "followup/mobile/runs/qk-final-on-*-64/time.jsonl", "A", "all"),
        ("MobileNetV3-small", "followup/vision/data/confirm-*/time.jsonl", "A", "B"),
        ("MobileNetV3-small-b4", "followup/vision_batch4/raw/rep-*/time.jsonl", "A", "B"),
        ("ConvBERT-small", "followup/attention/raw/final-*/times.jsonl", "A", "mul-all"),
        ("Falcon-RW-1B-QKV", "falcon/raw/qkv-time-*-32/timings.jsonl", "A-on", "B-on"),
        ("Falcon-RW-1B-full", "falcon/raw/full-time-*-32/timings.jsonl", "A-on", "B-on"),
    ]
    out = {}
    for label, source, a, b in cases:
        samples = defaultdict(list)
        for f in sorted(SOURCE.glob(source)):
            blocks = defaultdict(list)
            for r in rows(f):
                mode = r.get("method", r.get("mode", "ordinary"))
                blocks[mode,r["arm"]].append(r["event_us"])
            for m in sorted({x[0] for x in blocks}):
                samples[m].append([st.median(blocks[m,arm]) for arm in (a,b)])
        for mode, pairs in samples.items():
            n = len(pairs)
            ratios = [math.log(y / x) for x,y in pairs]
            mu = st.mean(ratios)
            q = {5:2.776445105,7:2.446911851,9:2.306004135}[n]
            d = q * st.stdev(ratios) / math.sqrt(n)
            out[label,mode] = [n, st.mean(x for x,y in pairs), st.mean(y for x,y in pairs),
                               *[-100*math.expm1(v) for v in (mu,mu+d,mu-d)], source]
    with FIXTURE.open() as f:
        expected = {(r["case"],r["mode"]):r for r in csv.DictReader(f)}
    if out.keys() != expected.keys():
        raise ValueError(f"Different pilot cells: {out.keys() ^ expected.keys()}")
    with (BUILD / "effects.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["case","mode","processes","A_us","B_us","reduction_pct","lower95","upper95","raw_glob"])
        for key, values in out.items():
            w.writerow([*key, *values])
            fixture = expected[key]
            for column, value in zip(("processes","A_us","B_us","reduction_pct","lower95","upper95"), values):
                if abs(float(fixture[column])-value) > (0 if column == "processes" else 0.005001):
                    raise ValueError(f"{key} {column}: expected {fixture[column]}, computed {value}")
            print(f"{key[0]} {key[1]}: {values[3]:+.2f}% reduction [{values[4]:.2f}, {values[5]:.2f}]")

def screens():
    trials = [
        ("MobileBERT-QK","mobile/runs/qk-screen/time.jsonl"),
        ("MobileBERT-automatic","mobile/runs/native-screen-on-0-64/time.jsonl"),
        ("MobileNetV3-SE","vision/data/se-screen/time.jsonl"),
        ("MobileNetV3-linear","vision/data/linear-screen/time.jsonl"),
        ("MobileNetV3-ablation","vision/data/se-ablation-screen/time.jsonl"),
        ("ShuffleNetV2","vision/data/screen1/time.jsonl"),
        ("ConvBERT-small","attention/raw/screen/times.jsonl"),
        ("SqueezeNet","fire/raw/time/data.jsonl"),
        ("TinyStories","rope/raw/time/data.jsonl"),
    ]
    with (BUILD/"screens.csv").open("w",newline="") as h:
        w = csv.writer(h)
        w.writerow(["case","mode","arm","blocks","A_us","arm_us","reduction_pct","source"])
        for case, relative in trials:
            obs = defaultdict(list)
            for row in rows(SOURCE/"followup"/relative):
                if "event_us" in row:
                    obs[row.get("mode",row.get("method")),row["arm"]].append(row["event_us"])
            for mode, arm in sorted(obs):
                baseline = st.median(obs[mode,"A"])
                variant = st.median(obs[mode,arm])
                w.writerow([case,mode,arm,len(obs[mode,arm]),baseline,variant,100*(1-variant/baseline),relative])

def verify_screens():
    with (BUILD / "screens.csv").open() as h:
        computed = {(r["case"],r["mode"],r["arm"]):r for r in csv.DictReader(h)}
    with (FIXTURE.parent/"preliminary_screens.csv").open() as h, (BUILD/"screen_rounding.csv").open("w",newline="") as out:
        w = csv.writer(out)
        w.writerow(["case","mode","arm","reported_pct","from_raw_pct","difference_pp","status"])
        for row in csv.DictReader(h):
            key = row["model"],row["mode"],row["arm"]
            values = computed[key]
            estimated = float(values["reduction_pct"])
            old = float(row["reported_reduction_pct"])
            a,b = float(row["A_us"]),float(row["arm_us"])
            if any(abs(float(values[k])-float(row[k])) > 0.005001 for k in ("A_us","arm_us")):
                raise ValueError(f"{key}: screening medians do not match")
            # The historical screen table rounded times before computing some
            # percentages. Bound the error from a half-unit in each last digit.
            lo = 100*(1-(b+0.005)/(a-0.005))
            hi = 100*(1-(b-0.005)/(a+0.005))
            if not lo-0.000051 <= old <= hi+0.000051:
                raise ValueError(f"{key}: screen percentage {old} outside rounding bounds [{lo},{hi}]")
            w.writerow([*key,old,estimated,estimated-old,"consistent within rounding"])

def accuracy():
    # Count comparison records, including repeated checks. A row is not an
    # independent input, and a matching NaN pattern is not evidence of accuracy.
    with (BUILD/"validation.csv").open("w",newline="") as out, (BUILD/"failures.csv").open("w",newline="") as failed:
        w = csv.writer(out)
        g = csv.writer(failed)
        w.writerow(["file","criterion","records","passed","failed"])
        g.writerow(["file","record_1based","criterion","reference","candidate","input"])
        for group in ("experiment1","cases2","model","falcon","followup"):
            folder = SOURCE/group
            files = sorted([*folder.rglob("*.jsonl"), *folder.rglob("checks.json")])
            for f in files:
                data = rows(f) if f.suffix == ".jsonl" else json.loads(f.read_text())
                counts = defaultdict(list)
                for i,r in enumerate(data,1):
                    if not isinstance(r,dict):
                        continue
                    for k in ("close","pass_tol","close_equal_nan"):
                        if not isinstance(r.get(k),bool):
                            continue
                        counts[k].append(r[k])
                        if not r[k]:
                            g.writerow([f.relative_to(SOURCE),i,k,r.get("pair",r.get("ref",r.get("reference"))),
                                r.get("arm",r.get("other",r.get("candidate"))) if "scale" not in r else "",r.get("scale",r.get("seed",r.get("case",r.get("input"))))])
                for k,flags in counts.items():
                    w.writerow([f.relative_to(SOURCE),k,len(flags),sum(flags),len(flags)-sum(flags)])

if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True, parents=True)
    rebuild()
    independent()
    screens()
    verify_screens()
    accuracy()
