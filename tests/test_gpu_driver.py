"""Exercise the orchestration logic with archived records and no CUDA imports."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_study import Run, parse, read, inventory, save
from summarize_gpu import summarize


class DriverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def driver(self, *args):
        with patch.object(sys, "argv", ["gpu_study.py", "single", "--model", "mobilebert",
                                        "--pattern", "Q", "--smoke", "--output", str(self.base), *args]):
            return Run(parse())

    def test_resume_requires_a_completed_process(self):
        run = self.driver()
        with patch("subprocess.check_output", return_value="{}"):
            run.initialize()
        target = run.study / "variants/hf00-Q"
        target.mkdir(parents=True)
        # The archived variant program writes a provisional record before mapping.
        save(target / "result.json", {"state": "unmapped", "names": ["pending"]})
        def copy_completed(*args):
            target.mkdir()
            shutil.copyfile(ROOT / "outputs/survey/variants/hf00-Q/result.json", target / "result.json")
        call = ("variants/hf00-Q", "variant.py", [], "result.json", {"complete", "unmapped"})
        with patch.object(run, "command", side_effect=copy_completed) as command:
            run.stage(*call)
            run.stage(*call)
            self.assertEqual(command.call_count, 1)
        self.assertEqual(read(target / "result.json")["state"], "complete")
        with patch("subprocess.check_output", return_value="{}"):
            self.driver("--resume").initialize()
            (target / "result.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Completed data changed"):
                self.driver("--resume").initialize()

    def test_reconstruct_smoke_summary_from_archived_records(self):
        run = self.driver()
        run.receipts = self.base / "completed"
        run.receipts.mkdir()
        for path, files in (("raw/hf00", ["status.json"]), ("variants/hf00-Q", ["result.json"]),
                            ("timing/hf00-Q/1", ["done", "times.jsonl"])):
            target = run.study / path
            target.mkdir(parents=True)
            for name in files:
                source = ROOT / "outputs/survey" / path / name
                shutil.copyfile(source, target / name)
            save(run.receipts / (path.replace("/", "_") + ".json"), dict(path=path, hashes=inventory(target)))
        run.report()
        summary = read(self.base / "summary.json")
        self.assertFalse(summary["errors"])
        row, = summary["results"]
        self.assertEqual(row["pattern"], "Q")
        self.assertEqual(set(row["replicates"][0]["median_us"]), {"request", "ordinary", "replay", "local"})

    def test_training_tables_read_observations(self):
        target = self.base / "train/tv00"
        target.mkdir(parents=True)
        result = read(ROOT / "outputs/survey/train/tv00/result.json")
        save(target / "result.json", result)
        summarize(self.base, [])
        with (self.base / "summary/training_comparisons.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for obs in rows:
            data = result["comparisons"][obs["pair"]][obs["quantity"]]
            self.assertEqual(int(obs["outside"]), data["outside"])
        self.assertEqual(len(rows), sum(len(v) for v in result["comparisons"].values()))


if __name__ == "__main__":
    unittest.main()
