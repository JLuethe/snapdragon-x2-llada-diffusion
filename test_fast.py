import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


class FastDecoderTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "needs a C++17 compiler")
    def test_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "policy"
            subprocess.run(["c++", "-std=c++17", ROOT / "x2/test_policy.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_saved_traces(self):
        data = json.loads((ROOT / "results/fast.json").read_text())
        for run in data["profiles"]:
            turns = run["turns"]
            self.assertEqual(run["verified"]["projections"], 225 * sum(t["steps"] for t in turns))
            self.assertEqual([t["answer"] for t in turns], ["The capital of France is Paris."] * 2 + ["12", "x ** 2"])
            self.assertGreater(turns[-1]["reused_rows"], 0)
            self.assertEqual(turns[0]["ids"], data["cpu"]["ids"])
            self.assertEqual(turns[0]["ids"], data["full_refresh"]["ids"])
            for t in turns:
                self.assertEqual(t["steps"], len(t["trace"]))
                self.assertTrue(t["stopped"])
                self.assertIn(t["ids"][-1], (126081, 126348))
                self.assertNotIn(126336, t["ids"])
                self.assertEqual(len(t["ids"]), t["visible_tokens"] + 1)
                self.assertEqual(t["reused_rows"], sum(s["context"] - s["active"] for s in t["trace"]))
                for i, s in enumerate(t["trace"]):
                    self.assertTrue(0 < s["revealed"] <= s["scored"] <= s["active"] <= s["context"])
                    if i % t["refresh"] == 0:
                        self.assertEqual(s["active"], s["context"])
        self.assertEqual(data["full_refresh"]["reused_rows"], 0)
