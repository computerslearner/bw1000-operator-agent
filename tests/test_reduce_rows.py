import ast
import unittest

from agent.reduce_rows import proposals, validate_transfer
from agent.reduce_search import validate_graph
from optimization.reduce_variants import specialize_inline


SCAFFOLD = """def build(*shape_axes, block=256, threads=128):
    M, N = shape_axes
    if block < 1 or threads < 1: raise ValueError()
    @T.prim_func
    def reduce_sum_fp16():
        pass
    return tilelang.compile(reduce_sum_fp16, target=_target())
"""


class RowRetest(unittest.TestCase):
    def test_exact_scope_and_fallback(self):
        src = specialize_inline(SCAFFOLD, {"L03":[2,128]}, {"L02":"rows4","L04":"rows2"})
        ast.parse(src)
        self.assertIn("(2048, 4096)", src)
        self.assertNotIn("(512, 4096)", src)
        self.assertEqual(src.count("block == 256 and threads == 128"), 3)
        self.assertTrue(src.endswith(SCAFFOLD.splitlines(True)[-1]))
        for bad in ({"L04":"pack2"}, {"M01":"rows4"}, {"L02":"unknown"}):
            with self.assertRaises(ValueError):
                specialize_inline(SCAFFOLD, {"L03":[2,128]}, bad)
        with self.assertRaises(ValueError):
            specialize_inline(SCAFFOLD.replace("_target()", "other()"), {"L03":[2,128]}, {})

    def test_no_repeat_after_failed_branch(self):
        mapping = {"L02":"rows4", "L04":"rows4"}
        self.assertEqual(len(proposals([])), 4)
        self.assertEqual(len(proposals([{"mapping":mapping}])), 3)
        menu = proposals([{"mapping": mapping, "failed":["L04"]}])
        self.assertEqual(len(menu), 2)
        self.assertTrue(all(x["L04"] == "rows2" for x in menu.values()))

    def test_launch_dimensions_match(self):
        before = {"2048x8192":{}}
        after = {"2048x8192":{"graph":{"calls":[{"grid":[512,1,1],"block":[512,1,1]}]}}}
        validate_graph(before, after, {}, {"L04":"rows4"})
        with self.assertRaises(ValueError):
            validate_graph(before, after, {}, {"L04":"rows2"})

    def test_transfer_requires_confirmed_gains(self):
        rows = {k:{"status":"flat"} for k in range(9)}
        rows["L01"] = {"status":"gain"}
        prior = {"branches":{}, "wide":{"L01":"pack2"}, "decisions":{"shapes":rows}}
        validate_transfer(prior)
        rows["L01"]["status"] = "flat"
        with self.assertRaises(ValueError):
            validate_transfer(prior)
