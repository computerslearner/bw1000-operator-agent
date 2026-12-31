"""Q05 geometry support, route identity, and independent anchor vetoes."""
from dataclasses import replace
import base64
import unittest

from optimization.hip_geometry_routing import (
    affected, decide, group_shapes, route_table, split_options, split_portfolio, variant_for,
)
from optimization.hip_safe_baseline import build_safe_portfolio
from optimization.shape_registry import task_shapes
from runner.compiler import graph_record


class Routes(unittest.TestCase):
    def setUp(self):
        self.port = build_safe_portfolio("softmax_v1")
        self.rows = task_shapes(self.port.task_key)
        self.rid = "wide_aligned"
        self.rule = dict(parent_regime=self.rid, child_regime="more_rows", expr="M", op=">=", threshold=1024)
        self.mixed = {"M02": "loss", "L01": "flat", "L02": "gain", "L04": "gain"}

    def test_isolated_shape_not_deployed(self):
        conflict = {"M02": "loss", "L01": "loss", "L02": "flat", "L04": "gain"}
        self.assertEqual(split_options(self.port, self.rid, conflict), [])
        with self.assertRaises(ValueError):
            split_portfolio(self.port, self.rule, conflict=conflict)
        self.assertEqual(self.port.custom_splits, ())

    def test_inherited_branch_and_permutation(self):
        p = split_portfolio(self.port, self.rule, conflict=self.mixed)
        self.assertEqual(variant_for(p, "more_rows").hip_source, self.port.variants["__default__"].hip_source)
        self.assertEqual({s["shape_id"] for s in group_shapes(p)["more_rows"]}, {"L02", "L04"})
        rows = [dict(shape_id=str(i), values=[m, 4096]) for i, m in enumerate((1023, 1024, 1025))]
        self.assertEqual([r["regime_id"] for r in route_table(p, rows).values()],
                         ["wide_aligned", "more_rows", "more_rows"])
        self.assertEqual(route_table(p, rows), route_table(p, list(reversed(rows))))
        self.assertEqual(len(affected(self.port, p, self.rows)), 10)
        trial = p.with_variant(replace(variant_for(p, "more_rows"), hip_source="different"))
        self.assertEqual(affected(p, trial, self.rows), {"L02", "L04"})
        self.assertEqual(split_options(self.port, self.rid, self.mixed)[0]["expr"], "M")

    def test_refuse_exact_geometry_and_unearned_split(self):
        for change in (dict(expr="M*N"), dict(expr="shape_id"), dict(op="=="), dict(threshold=2049),
                       dict(threshold=4096), dict(child_regime="decode_short"), dict(magic_id=5)):
            with self.assertRaises(ValueError):
                split_portfolio(self.port, {**self.rule, **change}, conflict=self.mixed)
        with self.assertRaises(ValueError):
            split_portfolio(self.port, self.rule, conflict={k: "gain" for k in self.mixed})
        with self.assertRaises(ValueError):
            split_portfolio(self.port, self.rule, conflict={"L01": "gain"})

    def test_graph_symbol_only_does_not_prove_a_new_mechanism(self):
        def graph(sym, block):
            return graph_record({"binaries": [base64.b64encode(b"sample").decode()],
                                 "calls": [{"symbol": sym, "block": block}], "workspace": []})
        a, b, c = graph("a", 64), graph("b", 64), graph("a", 128)
        self.assertNotEqual(a["graph_sha256"], b["graph_sha256"])
        self.assertEqual(a["code_and_launch_sha256"], b["code_and_launch_sha256"])
        self.assertNotEqual(a["code_and_launch_sha256"], c["code_and_launch_sha256"])


class Promotion(unittest.TestCase):
    def setUp(self):
        self.anchor = {"wall": {"A": 2.0, "B": 1.55}, "candidate_id": "anchor", "pci": "pci",
                       "environment_id": "env", "input_hash": "inputs"}
        self.parent = {**self.anchor, "candidate_id": "parent"}
        self.trial = {**self.anchor, "candidate_id": "trial", "wall": {"A": 2.2, "B": 1.55}}
        self.windows = {"shapes": {"A": {"status": "gain", "speedups": [1.1] * 3},
                                   "B": {"status": "flat", "speedups": [1.] * 3}}}

    def decision(self, **other):
        return decide(**{"affected_ids": ["A", "B"], "parent": self.parent, "trial": self.trial,
                         "anchor": self.anchor, "versus_parent": self.windows,
                         "versus_anchor": self.windows, **other})

    def test_vetos_and_independent_preservation(self):
        self.assertTrue(self.decision()["promote"])
        for status in ("loss", "unstable", "unconfirmed", "flat"):
            direct = {"shapes": {**self.windows["shapes"], "B": {"status": status, "speedups": [.98]*3}}}
            d = self.decision(versus_parent=direct)
            self.assertFalse(d["promote"])
            self.assertEqual(d["to"], "parent")
            self.assertEqual(d["local_gains"], ["A"])
        self.assertFalse(self.decision(versus_anchor=None)["promote"])
        self.assertTrue(self.decision(parent=self.anchor, versus_anchor=None)["promote"])
        self.assertFalse(self.decision(trial={**self.trial, "wall": {"A": 2.3, "B": 1.49}})["promote"])
        self.assertFalse(self.decision(versus_parent={"shapes": {"A": self.windows["shapes"]["A"]}})["promote"])
        with self.assertRaises(ValueError):
            self.decision(trial={**self.trial, "pci": "other"})

    def test_dispatch_erases_benefit(self):
        flat = {"shapes": {k: {"status": "flat", "speedups": [1.001]*3} for k in "AB"}}
        self.assertFalse(self.decision(versus_parent=flat)["promote"])
        self.assertFalse(self.decision(versus_anchor=flat)["promote"])
