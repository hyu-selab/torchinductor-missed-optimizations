"""Describe fresh trials using their observed records, including unexpected cases."""
import csv
import json
from pathlib import Path


def write(folder, name, rows):
    if rows:
        with (folder / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def summarize(folder, rows):
    out = folder / "summary"
    out.mkdir(exist_ok=True)
    timing = out / "times.csv"
    request = {}
    if timing.is_file():
        with timing.open(encoding="utf-8-sig") as f:
            request = {r["case"]: r for r in csv.DictReader(f) if r["mode"] == "request"}
    models, training, checks = [], [], []
    for r in rows:
        key, kind = r["model"], r["pattern"]
        result = request.get(f"{key}-{kind}", {})
        tested = r["baseline_checks"] or []
        models.append(dict(
            model=key, baseline_state=r["baseline"],
            baseline_outside=sum(z["outside"] for z in tested) if tested else None,
            baseline_nonfinite=sum(z["nonfinite"] for z in tested) if tested else None,
            **r["counts"], tested_pattern=kind, variant_state=r.get("state"),
            net_events=r.get("net_events"), l3=r.get("l3"), outputs_pass=r.get("correct"),
            timing_processes=len(r["replicates"]), request_reduction_pct=result.get("reduction_pct"),
            request_verdict=result.get("result"), simultaneous_verdict=result.get("family_result")))
    for f in sorted((folder / "train").glob("*/result.json")):
        r = json.loads(f.read_text())
        for arm, step in r["arms"].items():
            for fx, scan in step["fx"].items():
                training.append(dict(model=r["k"], arm=arm, state=r["state"],
                                     direction="backward" if "backward" in fx else "forward",
                                     **scan["counts"], gradients_finite=step["grad_finite"],
                                     graph=str((f.parent / arm / fx).relative_to(folder))))
        for pair, items in r["comparisons"].items():
            for name, values in items.items():
                checks.append(dict(model=r["k"], pair=pair, quantity=name,
                                   outside=values["outside"], elements=values["elements"]))
    write(out, "observations.csv", models)
    write(out, "training_graphs.csv", training)
    write(out, "training_comparisons.csv", checks)
