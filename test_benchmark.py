import json
from pathlib import Path
import tempfile
import unittest

from benchmark import NAMES, read_case


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prefix = Path(tmp.name) / "case"
        self.prefix.with_suffix(".out").write_text(json.dumps(dict(
            prompt="hello", n=16, t=4, s=1, npu=True, cache=False, ids=[0]*16,
            answer="", wall_s=1, peak_child_kib=0, visible_tokens=0)))
        self.events = [f"HTP0 profile-op MUL_MAT|{n} x src -> out|usec 4 cycles 80 start 11"
                       for n in sorted(NAMES)]

    def parse(self):
        self.prefix.with_suffix(".log").write_text("fwd=1.0ms\n" + "\n".join(self.events))
        return read_case(self.prefix, "hello", 1, True)

    def test_complete(self):
        self.assertEqual(self.parse()["timed_calls"], 225)

    def test_zero_cycles(self):
        self.events[1] = self.events[1].replace("cycles 80", "cycles 0")
        with self.assertRaises(ValueError):
            self.parse()

    def test_duplicate_cannot_replace_missing_projection(self):
        self.events[0] = self.events[1]
        with self.assertRaises(ValueError):
            self.parse()


if __name__ == "__main__":
    unittest.main()
