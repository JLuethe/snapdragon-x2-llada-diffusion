from pathlib import Path
import json
import unittest

from chat import render
from x2.evidence import verify


class ChatTest(unittest.TestCase):
    def test_prompt_with_history(self):
        actual = render([("user", "Hi"), ("assistant", "Hello")], "  Line 1\nLine 2 😀  ")
        self.assertEqual(actual, "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
                         "<|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>"
                         "<|start_header_id|>user<|end_header_id|>\n\nLine 1\nLine 2 😀<|eot_id|>"
                         "<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_reset(self):
        self.assertEqual(render([], "Hi").count("<|eot_id|>"), 1)


class PackedTrace(unittest.TestCase):
    def setUp(self):
        self.events = []
        for i in range(32):
            for kind, roles in [("MUL_MAT_NX", ["attn_q", "attn_k", "attn_v"]),
                                ("MUL_MAT", ["attn_output"]),
                                ("MUL_MAT_NX_SWIGLU", ["ffn_gate", "ffn_up"]),
                                ("MUL_MAT", ["ffn_down"])]:
                operands = " x ".join(f"blk.{i}.{role}.weight" for role in roles)
                self.events.append(f"HTP0 profile-op {kind}|{operands}|cycles 15 start 0")
        self.events += ["HTP0 profile-op MUL_MAT|output.weight|cycles 1 start 0", "fwd=1ms"]

    def test_fused_counts(self):
        self.assertEqual(verify("\n".join(self.events), 1)["projections"], 225)

    def test_missing_or_duplicated(self):
        self.events[0] = self.events[4]
        with self.assertRaises(ValueError):
            verify("\n".join(self.events), 1)

    def test_repack_is_rejected(self):
        with self.assertRaises(ValueError):
            verify("rt-repack blk.0\n" + "\n".join(self.events), 1)

    def test_flash_requires_events(self):
        with self.assertRaises(ValueError):
            verify("\n".join(self.events), 1, True)

    def test_saved_answers(self):
        suite = json.loads(Path("results/x2.json").read_text())
        reference = json.loads(Path("results/bench.json").read_text())
        code = json.loads(Path("results/code-16.json").read_text())
        for case in ("resident", "packed", "profile", "mixed", "flash"):
            first, second = suite[case]["turns"]
            self.assertTrue(first["cold"])
            self.assertFalse(second["cold"])
            self.assertEqual(first["ids"], reference[0]["cpu"]["ids"])
            self.assertEqual(second["ids"], first["ids"])
        self.assertEqual([row["ids"] for row in suite["adaptive"]["turns"]],
                         [reference[0]["cpu"]["ids"], reference[1]["cpu"]["ids"], code["cpu"]["ids"]])
