"""Replay the translated historical analysis in a disposable copy of the data."""
from pathlib import Path
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/survey"
DEST = ROOT / "build/historical"


def compare(a, b, path):
    if a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            compare(a[k], b[k], f"{path}/{k}")
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b), 1):
            compare(x, y, f"{path} row {i}")
        return
    try:
        if math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12):
            return
    except (TypeError, ValueError):
        pass
    raise ValueError(f"{path}: expected {str(a)[:130]}, found {str(b)[:130]}")


def load(f):
    if f.suffix == ".csv":
        with f.open(encoding="utf-8-sig", newline="") as src:
            return list(csv.DictReader(src))
    if f.suffix == ".json":
        return json.loads(f.read_text())
    return f.read_bytes()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as base:
        folder = Path(base) / "outputs/survey"
        shutil.copytree(SOURCE, folder, ignore=shutil.ignore_patterns("summary", "__pycache__"))
        for name in ["pq-audit.csv", "pq-screens.csv"]:
            (folder / "literature" / name).unlink()
        for script in ["aggregate", "workload", "extra_stats", "extra_work", "audit_pq", "audit_v"]:
            with (DEST / (script + ".log")).open("w") as log:
                subprocess.run([sys.executable, "-B", folder / "code" / (script + ".py")],
                               cwd=base, stdout=log, check=True)
        files = sorted(p.relative_to(SOURCE) for p in (SOURCE / "summary").rglob("*") if p.is_file())
        files += [Path("literature/pq-audit.csv"), Path("literature/pq-screens.csv")]
        for name in files:
            compare(load(SOURCE / name), load(folder / name), name)
            (DEST / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(folder / name, DEST / name)
        print(f"Matched {len(files)} historical tables and patches. V site audit passed.")


if __name__ == "__main__":
    main()
