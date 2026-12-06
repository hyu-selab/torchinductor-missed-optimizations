"""Aggregate independent process medians from ordinary and captured execution."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("model_summary", HERE.parent / "summarize.py")
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def main(runs, output):
    result={}
    data=[]
    for rep in sorted(runs.iterdir()):
        if not (rep/"done").is_file():
            continue
        rows=parent.rows(rep/"timings.jsonl")
        for mode in ["ordinary","replay"]:
            for metric in ["cuda_us","host_us"]:
                v={k:median(r[metric] for r in rows if r["mode"]==mode and r["label"]==k) for k in ["A","B","C","A_control"]}
                for a,b in [("A","B"),("A","C"),("C","B"),("A","A_control")]:
                    key=a+"/"+b
                    v[key+" speedup"]=v[a]/v[b]
                    v[key+" pct"]=100*(1-v[b]/v[a])
                    v[key+" delta_us"]=v[a]-v[b]
                data.append(dict(rep=int(rep.name),metric=metric,mode=mode,**v))
    for mode in ["ordinary","replay"]:
        for metric in ["cuda_us","host_us"]:
            group=[r for r in data if r["mode"]==mode and r["metric"]==metric]
            if group:
                result[mode+"_"+metric]={k:parent.summarize([r[k] for r in group]) for k in group[0] if k not in ("rep","metric","mode")}
    profile={}
    for path in (runs / "0").glob("profile-*.json"):
        events=json.loads(path.read_text())
        kernels=[e for e in events if not e["name"].startswith(("Memset","Memcpy"))]
        profile[path.stem]={"device_events":len(events),"kernel_count":len(kernels),"sum_kernel_us":sum(e["duration_us"] for e in kernels)}
    output.mkdir(parents=True,exist_ok=True)
    (output/"summary.json").write_text(json.dumps(result,indent=2))
    (output/"profile-summary.json").write_text(json.dumps(profile,indent=2))
    if data:
        with (output/"process-medians.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,default=HERE/"runs")
    p.add_argument("--output",type=Path,default=HERE)
    args=p.parse_args()
    main(args.runs,args.output)
