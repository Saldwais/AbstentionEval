import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from abstention_eval.__main__ import main


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def file(self, name, text):
        p = self.root / name
        p.write_text(text, encoding="utf-8")
        return str(p)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(args))
        except SystemExit as exc:
            code = exc.code
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def predictions(self):
        return self.file("p.csv", "id,confidence,correct\np1,0.9,1\np2,0.9,0\np3,0.2,0\n")

    def test_subgroups_reveal_differences_under_same_threshold(self):
        p = self.predictions()
        g = self.file("g.csv", "id,group\np3,ar\np1,en\np2,ar\n")
        code, out, err = self.run_cli(p, "--threshold", "0.5", "--groups", g)
        self.assertEqual(code, 0, err)
        ar, en = out["subgroups"]["groups"]
        self.assertEqual((ar["group"], ar["sample_size"]), ("ar", 2))
        self.assertEqual(ar["policy"]["coverage"], 0.5)
        self.assertEqual(ar["policy"]["risk"], 1)
        self.assertEqual(en["policy"]["risk"], 0)
        self.assertAlmostEqual(ar["brier"], (0.81 + 0.04) / 2)
        _, default, _ = self.run_cli(p, "--threshold", "0.5")
        out.pop("subgroups")
        self.assertEqual(out, default)

    def test_holdout_uses_frozen_global_policy(self):
        tune = self.file("tune.csv", "id,confidence,correct\nt1,0.9,0\nt2,0.8,0\n")
        p = self.predictions()
        g = self.file("g.csv", "id,group\np1,en\np2,ar\np3,ar\n")
        code, out, err = self.run_cli(tune, "--heldout", p, "--target-risk", "0", "--groups", g)
        self.assertEqual(code, 0, err)
        self.assertEqual(out["subgroups"]["evaluated_on"], "holdout")
        for group in out["subgroups"]["groups"]:
            self.assertEqual(group["policy"]["answered"], 0)
            self.assertIsNone(group["policy"]["risk"])

    def test_incomplete_mismatched_and_invalid_mapping_fail(self):
        p = self.predictions()
        for mapping in [
            "id,group\np1,en\n",
            "id,group\np1,a\np2,b\np3,c\np4,d\n",
            "id,group\np1,a\np1,b\np2,b\np3,c\n",
            "id,group\np1,\np2,b\np3,c\n",
            "id,label\np1,a\n",
        ]:
            with self.subTest(mapping=mapping):
                output = self.root / "out.json"
                g = self.file("g.csv", mapping)
                code, out, err = self.run_cli(p, "--groups", g, "--output", str(output))
                self.assertEqual(code, 2)
                self.assertFalse(output.exists())
                self.assertTrue(err)
