import unittest
from agent.matrix_transfer import nearest, PANEL
from analysis.inherited_results import credit
from optimization.shape_registry import task_shapes


class ResultsTests(unittest.TestCase):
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
