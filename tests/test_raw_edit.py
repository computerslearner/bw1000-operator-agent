import unittest

from agent.raw_edit import packet, render, validate


class RawEdit(unittest.TestCase):
    def test_fallback(self):
        original = "def build(*dims, block=256, threads=128):\n    return old(*dims)\n"
        result = render(original, (257,1025,513), True, "with T.Kernel(1) as i:\n    C[i,0]=bias[0]")
        self.assertIn("if dims != (257, 1025, 513):", result)
        self.assertIn("return _raw_parent(*dims", result)
        self.assertIn("C[i, 0] = bias[0]", result)

    def test_dtk_alias_is_controlled(self):
        raw = "def build(*dims, block=256, threads=128): return original()\n"
        body = "with T.Kernel(1) as bx:\n    T.gemm(a,b,c)"
        before = render(raw, (1,2,3), False, body)
        after = render(raw, (1,2,3), False, body, gfx936_alias=True)
        self.assertNotIn("import_source", before)
        self.assertEqual(after.count("T.import_source("), 1)
        self.assertIn("__builtin_amdgcn_mmac_f32_16x16x16f16", after)
        self.assertEqual(after.split("def _raw_target")[0], before.split("def _raw_target")[0])

    def test_scope(self):
        for stmt in ("import os", "return C", "T.import_source('x')", "A[i,0]=1",
                     "T = 2", "open('x')", "T.Kernel.__class__"):
            with self.subTest(stmt=stmt), self.assertRaises(ValueError):
                validate("with T.Kernel(1) as i:\n    " + stmt)

    def test_blind(self):
        row = dict(phase="timed", metrics={"wall_vs_g0": 5}, winner=True, torch=3,
                   graph="secret", pair="secret", body="body")
        blind = packet("raw", [1,2,3], False, [row], False)
        self.assertEqual(blind["attempts"], [dict(status="timed", body="body")])
        self.assertEqual(packet("raw", [1,2,3], False, [row], True)["attempts"][0]["metrics"],
                         row["metrics"])
