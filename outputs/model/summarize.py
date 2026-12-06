"""Produce paired statistics from independent process repeats; units are microseconds."""
import argparse
import csv
import gzip
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
T975 = {1:12.706, 2:4.303, 3:3.182, 4:2.776, 5:2.571, 6:2.447, 7:2.365, 8:2.306, 9:2.262}


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def summarize(values):
    n = len(values)
    if n < 2:
        return {"n":n,"mean":st.mean(values),"ci95":None}
    se = st.stdev(values) / math.sqrt(n)
    mu = st.mean(values)
    q = T975[n-1]
    return dict(n=n, mean=mu, variance=st.variance(values), ci95=[mu-q*se,mu+q*se])


def traces(run):
    result = {}
    for label in ["A","B"]:
        with gzip.open(run/f"matcher-{label}.jsonl.gz","rt") as f:
            evts=[json.loads(s) for s in f]
        ops=Counter(x["event"] for x in evts)
        applied=Counter((x["kind"],x["name"],x["pattern"]) for x in evts if x["event"]=="entry_apply")
        profile=json.loads((run/f"kernels-{label}.json").read_text())
        kk=[x for x in profile if not x["name"].startswith(("Memcpy","Memset"))]
        code=next((run/("trace-"+label)).rglob("output_code.py")).read_text()
        import re
        n_triton=len(set(re.findall(r"(?m)^([a-zA-Z_][a-zA-Z_0-9]*)\s*=\s*async_compile.triton\(",code)))
        result[label]=dict(events=ops, successful_guards=sum(bool(x["returned"]) for x in evts if x["event"]=="guard"),
           applied=[{"kind":k[0],"handler":k[1],"pattern":k[2],"count":v} for k,v in applied.items()],
           runtime_kernels=len(kk), device_memory_events=len(profile)-len(kk), generated_triton_definitions=n_triton,
           sampled_kernel_sum_us=sum(x["duration_us"] for x in kk))
    return result


def main(runs, output):
    output.mkdir(parents=True, exist_ok=True)
    metrics=defaultdict(list)
    trace={}
    correctness={}
    for run in sorted(runs.glob("*")):
        if not (run/"done").is_file(): continue
        scope, setting, job, rep, seq=run.name.split("-")
        if job=="trace":
            trace[scope+"-"+setting] = traces(run)
        if job!="time":
            q=rows(run/"correctness.jsonl"); correctness[run.name]=dict(rows=len(q),
                passed=sum(r["close"] for r in q), max_abs_finite_pairs=max(r["max_abs_finite_pairs"] for r in q),
                max_bit_fraction=max(r["bit_difference_rate"] for r in q),
                nonfinite_class_mismatch=sum(r["nonfinite_class_mismatch"] for r in q))
        else:
            q=rows(run/"timings.jsonl")
            for metric in ["cuda_us","host_us"]:
                med = {label:st.median(r[metric] for r in q if r["label"]==label) for label in ["A","B","A_control"]}
                metrics[(scope,setting,metric)].append(dict(rep=int(rep),**med, delta=med["A"]-med["B"],
                         ratio=med["A"]/med["B"], reduction=100*(1-med["B"]/med["A"]),
                         aa_delta=med["A"]-med["A_control"],aa_pct=100*(1-med["A_control"]/med["A"])))
    (output/"trace-summary.json").write_text(json.dumps(trace,indent=2))
    (output/"correctness-summary.json").write_text(json.dumps(correctness,indent=2))
    stats={}
    process=[]
    for (scope,setting,metric),data in sorted(metrics.items()):
        stats["-".join((scope,setting,metric))] = {k:summarize([r[k] for r in data]) for k in data[0] if k!="rep"}
        process += [dict(scope=scope,setting=setting,metric=metric,**r) for r in data]
    for scope in ("head","full"):
        for metric in ("cuda_us","host_us"):
            on={r["rep"]:r for r in metrics[(scope,"on",metric)]}
            off={r["rep"]:r for r in metrics[(scope,"off",metric)]}
            if on.keys() & off.keys():
                stats["-".join((scope,"interaction",metric))] = summarize([
                    on[r]["delta"]-off[r]["delta"] for r in sorted(on.keys() & off.keys())])
    (output/"timing-summary.json").write_text(json.dumps(stats,indent=2))
    if process:
        with (output/"process-medians.csv").open("w",newline="") as fp:
            wr=csv.DictWriter(fp,fieldnames=list(process[0])); wr.writeheader(); wr.writerows(process)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    main(args.runs, args.output)
