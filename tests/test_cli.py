from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).parents[1]


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "abstention_eval", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True)

    def test_stdout_json(self):
        r = self.run_cli("examples/validation.csv", "--target-risk", ".1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["policy"]["point"]["answered"], 4)

    def test_threshold_json(self):
        r = self.run_cli("examples/heldout.csv", "--threshold", ".9")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["policy"]["point"]["risk"], .25)

    def test_file_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            r = self.run_cli("examples/validation.csv", "--output", path)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(path.read_text())["sample_size"], 12)
            self.assertFalse(r.stdout)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            path.write_text("do not overwrite")
            r = self.run_cli("examples/validation.csv", "--output", path)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(path.read_text(), "do not overwrite")

    def test_missing_file(self):
        r = self.run_cli("does-not-exist.csv")
        self.assertEqual(r.returncode, 2)
        self.assertIn("error:", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_invalid_argument_has_clean_exit(self):
        r = self.run_cli("examples/validation.csv", "--threshold", "NaN")
        self.assertEqual(r.returncode, 2)
        self.assertIn("finite probability", r.stderr)

    def test_mutually_exclusive(self):
        r = self.run_cli("examples/validation.csv", "--threshold", ".9", "--target-risk", ".1")
        self.assertEqual(r.returncode, 2)

    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.csv"
            path.write_text('id,confidence,correct\n"a,0.8,1')
            r = self.run_cli(path)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn("Traceback", r.stderr)

    def test_help(self):
        r = self.run_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("--target-risk", r.stdout)
