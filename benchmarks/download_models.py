"""Download only the requested public checkpoint files and verify every SHA-256."""
import argparse
import csv
import hashlib
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = {r["id"]: r for r in csv.DictReader((HERE / "models.csv").read_text().splitlines())}
FILES = list(csv.DictReader((HERE / "files.csv").read_text().splitlines()))
IMAGES = list(csv.DictReader((HERE / "images.csv").read_text().splitlines()))


def select(name):
    aliases = {"mobilebert": "hf00", "falcon-rw-1b": "hf01", "convbert-small": "hf03",
               "mobilenetv3-small": "tv06"}
    lower = name.lower()
    for key, row in PANEL.items():
        if key == aliases.get(lower, lower) or lower == row["name"].lower():
            return key
    raise ValueError(f"Unknown checkpoint {name!r}. See benchmarks/models.csv.")


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Expected {expected}, found {actual}.")


def fetch(row, base, offline=False):
    base = base.resolve()
    destination = base / row["relative_path"]
    if not destination.resolve().is_relative_to(base / "work"):
        raise ValueError("The destination is outside the working directory.")
    if destination.is_file():
        verify(destination, row["sha256"])
        return
    if offline:
        raise FileNotFoundError(f"Missing {destination} in offline mode.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print("Fetching", row["url"], flush=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        part = Path(stream.name)
    try:
        subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
                        "--retry", "3", "--connect-timeout", "30", "--max-time", "3600",
                        "--output", str(part), row["url"]], check=True)
        verify(part, row["sha256"])
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)


def prepare(key, base, offline=False):
    entries = [r for r in FILES if r["id"] == key]
    if not entries:
        raise ValueError(f"No files for {key}.")
    if PANEL[key]["library"] != "Transformers":
        entries.append(IMAGES[0])
    for row in entries:
        fetch(row, base, offline)
    print(f"Verified {key} ({len(entries)} files).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", action="append", help="Panel ID or model name. Repeat for multiple checkpoints.")
    group.add_argument("--all", action="store_true", help="Include the supplemental photographs.")
    parser.add_argument("--output", type=Path, required=True, help="Independent run directory.")
    parser.add_argument("--offline", action="store_true", help="Only check existing files.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output in ROOT.parents or output == ROOT or output.is_relative_to(ROOT / "outputs"):
        parser.error("Choose a separate run directory.")
    for key in PANEL if args.all else map(select, args.model):
        prepare(key, output, args.offline)
    if args.all:
        for item in IMAGES[1:]:
            fetch(item, output, args.offline)
