"""Reconstruct the panel and checkpoint inventory from archived observations."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVISIONS = {
    "hf00": "1f90a6c24c7879273a291d34a849033eba2dbc0f",
    "hf01": "e4b9872bb803165eb22f0a867d4e6a64d34fce19",
    "hf03": "9a11330184f20d78feb3fd45edd1e8dad23205e8",
}
LIBRARIES = {"tv": "torchvision", "hf": "Transformers", "timm": "timm"}


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(source, target):
    panel = list(csv.DictReader((source / "env/panel.csv").read_text(encoding="utf-8-sig").splitlines()))
    models, files = [], []
    for item in panel:
        key = item["id"]
        rec = read(source / "env/weights" / f"{key}.json")
        candidates = [source / folder / key / "status.json" for folder in ("retry", "raw")]
        status = next(read(f) for f in candidates if f.exists() and read(f)["state"] == "complete")
        if not rec["ready"] or rec["name"] != status["name"] or not status["executed"]:
            raise ValueError(key)
        repo = rec.get("repo", rec["name"])
        revision = rec.get("rev", REVISIONS.get(key, ""))
        home = rec.get("local", f"work/survey/weights/{key}")
        for name, digest in rec["files"].items():
            url = rec.get("url", f"https://huggingface.co/{repo}/resolve/{revision}/{name}")
            files.append(dict(id=key, filename=name, relative_path=f"{home}/{name}", url=url, sha256=digest))
        main = next(x for x in files if x["id"] == key and x["filename"].endswith((".pth", ".bin", ".safetensors")))
        validated = not any(x["outside"] or x["nonfinite"] for x in status["baseline"])
        variants, notes = {}, []
        if not validated:
            notes.append("The baseline output check failed.")
        for kind, n in status["counts"].items():
            if not n:
                continue
            case = f"{key}-{kind}"
            variant = read(source / "variants" / case / "result.json")
            runs = sum(1 for _ in (source / "timing" / case).glob("*/whole.done"))
            variants[kind] = dict(case=case, occurrences=n, transformation=variant["state"],
                                  net_events=variant.get("net_events"), l3=variant.get("l3"),
                                  outputs_pass=variant.get("correct"), timed_processes=runs)
            if not runs:
                why = ("no mapped rewrite" if not variant["names"] else
                       "no additional optimization" if not variant["l3"] else
                       "output validation failed" if not variant["correct"] else "no completed timing")
                notes.append(f"{kind}: {why}.")
        if not variants:
            notes.append("No eligible Q, P, or V signature.")
        text = item["lib"] == "hf"
        shape = status["input"]
        models.append(dict(id=key, name=rec["name"], architecture=rec["kind"], library=LIBRARIES[rec["lib"]],
                           checkpoint=rec.get("enum", repo), revision=revision,
                           weights_url=main["url"], weights_sha256=main["sha256"],
                           input_shape=json.dumps(shape), batch_size=shape[0],
                           sequence_length=shape[1] if text else "", image_size="" if text else "x".join(map(str, shape[-2:])),
                           input_dtype="int64" if text else "float32", precision="FP32", mode="inference",
                           model_seed=1974, token_seed=203 if text else "", variant_input_seeds="0 (primary), 7, 37" if variants else "",
                           fullgraph=True, dynamic=False, freezing=status["freeze"], automatic_cuda_graphs=False,
                           compiled=bool(status["graphs"]), executed=status["executed"], baseline_pass=validated,
                           **status["counts"], transformations=json.dumps(variants, separators=(",", ":")),
                           notes=" ".join(notes)))
    target.mkdir(exist_ok=True, parents=True)
    write(target / "models.csv", models)
    write(target / "files.csv", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/survey")
    parser.add_argument("--output", type=Path, default=ROOT / "build/manifest")
    args = parser.parse_args()
    build(args.source, args.output)
