import json
from pathlib import Path
import tempfile
import unittest

from benchmark import NAMES, read_case, compare
from checks import visible_length


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prefix = Path(tmp.name) / "case"
        self.prefix.with_suffix(".out").write_text(json.dumps(dict(
            prompt="hello", n=16, t=4, s=1, npu=True, cache=False, ids=[126081]*16,
            answer="", wall_s=1, peak_child_kib=0, visible_tokens=0)))
        self.events = [f"HTP0 profile-op MUL_MAT|{n} x src -> out|usec 4 cycles 80 start 11"
                       for n in sorted(NAMES)]

    def parse(self):
        self.prefix.with_suffix(".log").write_text("\n".join(self.events) + "\nfwd=1.0ms\n")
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


    def test_misplaced_event_between_passes(self):
        data = json.loads(self.prefix.with_suffix(".out").read_text())
        data["s"] = 2
        self.prefix.with_suffix(".out").write_text(json.dumps(data))
        lines = self.events[:-1] + ["fwd=1ms", self.events[-1]] + self.events + ["fwd=2ms"]
        self.prefix.with_suffix(".log").write_text("\n".join(lines))
        with self.assertRaises(ValueError):
            read_case(self.prefix, "hello", 2, True)

    def test_truncated(self):
        self.prefix.with_suffix(".log").write_text("\n".join(self.events))
        with self.assertRaises(ValueError):
            read_case(self.prefix, "hello", 1, True)

    def test_extra_zero_cycle(self):
        self.events.append(self.events[0].replace("cycles 80", "cycles 0"))
        with self.assertRaises(ValueError):
            self.parse()


class Answers(unittest.TestCase):
    def test_end_markers(self):
        for marker in (126081, 126348):
            self.assertEqual(visible_length([42, marker, 43], 3), 1)
        self.assertEqual(visible_length([1, 2, 3], 3), 3)

    def test_invalid_tokens(self):
        for stream in ([], [-1], [126336], [126464], [True]):
            with self.assertRaises(ValueError):
                visible_length(stream, 1)

    def test_padding_difference(self):
        result = compare(dict(ids=[1, 126348, 3], answer="a"), dict(ids=[1, 126348, 4], answer="a"))
        self.assertTrue(result["answer_matches"])
        self.assertFalse(result["all_ids_match"])
        self.assertEqual(result["first_different_slot"], 2)


if __name__ == "__main__":
    unittest.main()
