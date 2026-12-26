import unittest
from agent.matrix_transfer import nearest, PANEL
from analysis.inherited_results import credit
from optimization.shape_registry import task_shapes


class ResultsTests(unittest.TestCase):
    def test_active_does_not_offer_keep_or_repeat(self):
        from agent.active_challenge import alternatives
        from types import SimpleNamespace
        t=SimpleNamespace(task="layernorm_compat_v1",dims={"M03":[1024,256]})
        choices=alternatives(t,{"M03":"row128"},{"M03":{"row64"}})["M03"]
        self.assertTrue(choices)
        self.assertFalse({"row128","row64","KEEP"}.intersection(choices))

    def test_incomplete_model_response_must_match_receipts(self):
        from agent.active_challenge import invalid
        from unittest.mock import patch
        from pathlib import Path
        with patch("agent.active_challenge.read") as read, patch("agent.active_challenge.receipt") as ref:
            read.return_value=dict(status="invalid_response",request_sha256="a",response_sha256="b")
            ref.side_effect=lambda p:dict(sha256="a" if p.name=="request.json" else "b")
            self.assertTrue(invalid(Path(".")))
            read.return_value["response_sha256"]="c"
            self.assertFalse(invalid(Path(".")))

    def test_predeclared_panel(self):
        for task in ("matmul_v1","matmul_bias_silu_v1"):
            dims={row["shape_id"]:row["values"] for row in task_shapes(task)}
            self.assertEqual([nearest(row,dims) for row in PANEL],
                             ["M01","M02","M04","L02","L03","L04"])
            with self.assertRaises(ValueError):
                nearest(dims["M04"],dims)
            with self.assertRaises(ValueError):
                nearest([18,23,39],dims)

    def test_no_credit_for_same_graph_or_missing_pair(self):
        self.assertEqual(credit("same","same","gain"),"same_graph")
        self.assertEqual(credit("b","a","loss"),"loss")
        with self.assertRaises(ValueError):
            credit("new","old",None)
