import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev, variance
from collections import Counter
def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str))

ROOT = Path(__file__).resolve().parent
T4 = 2.7764451051977987


def stats(a, log=False):
    if len(a) != 5:
        raise ValueError(f"Expected five process replicates, got {len(a)}")
    raw = list(a)
    if log: a=[math.log(v) for v in a]
    m=mean(a); half=T4*stdev(a)/math.sqrt(len(a))
    conv=math.exp if log else lambda v:v
    return {"estimate":conv(m),"lo95":conv(m-half),"hi95":conv(m+half),
            "process_values":raw,"process_variance":variance(raw)}


def timings(files, sub, labels, metric="event_us"):
    per_proc=[]
    for f in files:
        with f.open() as io:
            rows=list(csv.DictReader(io))
        if sub: rows=[r for r in rows if r["kind"]==sub]
        per_proc.append({name:median(float(r[metric]) for r in rows if r["variant"]==name) for name in labels})
    d = {name:stats([p[name] for p in per_proc]) for name in labels}
    pair_list = [("A","B"),("A","A2")] if sub else [("A-on","B-on"),("A-off","B-off"),("A-on","A2-on")]
    for l,r in pair_list:
        ratios=[p[l]/p[r] for p in per_proc]
        d[l+"/"+r]=stats(ratios,log=True)
        s=d[l+"/"+r];s["decrease_pct"]=100*(1-1/s["estimate"])
    if not sub:
        d["paired_interaction_us"]=stats([(p["A-on"]-p["B-on"])-(p["A-off"]-p["B-off"]) for p in per_proc])
        d["paired_interaction_ratio"]=stats([(p["A-on"]/p["B-on"])/(p["A-off"]/p["B-off"]) for p in per_proc],log=True)
    return d


def summarize(case):
    dest=ROOT/"raw"/case
    res={}
    for mode in ("graph","direct"):
        res[mode]=timings(sorted(dest.glob("time-*/times.csv")),mode,["A","B","A2"])
        res[mode+"_host"]=timings(sorted(dest.glob("time-*/times.csv")),mode,["A","B","A2"],"host_us")
    if len(list(dest.glob("ablation-time-*/times.csv")))==5:
        res["ablation"]=timings(sorted(dest.glob("ablation-time-*/times.csv")),None,["A-on","B-on","A-off","B-off","A2-on"])
    res["probes"]={}
    for x in sorted(dest.glob("probe-*")):
        d=json.loads((x/"compile.json").read_text())
        k=json.loads((x/"gpu_events.json").read_text())
        res["probes"][x.name]={"generated":d["kernels_generated"],"gpu_activities":len(k["events"]),
         "kernel_sum_us_single_profile":k["kernel_us_excluding_memory_api"]}
    data=json.loads((dest/"check"/"checks.json").read_text())
    checks={}
    for cat, select in [("random",lambda r:r["input"].startswith("seed")),("edge",lambda r:not r["input"].startswith("seed"))]:
        for pair in ("Ae-Be","Ae-Ac","Ae-Bc","Ac-Bc"):
            rows=[r for r in data if select(r) and r["pair"]==pair]
            rel=[r["max_rel_finite"] for r in rows if isinstance(r["max_rel_finite"],(float,int))]
            checks[cat+" "+pair]={"count":len(rows),"close":sum(r["close_equal_nan"] for r in rows),"bit_exact":sum(r["bit_exact"] for r in rows),
                "max_abs_finite":max(r["max_abs_finite"] for r in rows if r["max_abs_finite"] is not None),
                "max_rel_finite_nonzero":max(rel) if rel else None,
                "failed":[[r["input_shape"],r["input"]] for r in rows if not r["close_equal_nan"]],
                "different_elements":sum(r["different_bits_elements"] for r in rows),"max_different_fraction":max(r["different_fraction"] for r in rows)}
    res["checks"]=checks
    return res

if __name__=="__main__":
    dump(ROOT/"summary.json",{k:summarize(k) for k in ("activation","rope")})
