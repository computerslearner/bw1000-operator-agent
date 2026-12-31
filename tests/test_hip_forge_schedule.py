"""Coverage, cooldown, feedback, budget, and immutable round limits."""
from dataclasses import replace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.hip_forge_generation import save
from agent.hip_forge_runtime import portable_inputs, sha

from agent.hip_forge_schedule import Ledger, Limits, StopBudget, eligible, round_limit, trend
from optimization.hip_geometry_routing import group_shapes
from optimization.hip_gfx936_library import SKELETON_CATALOG
from optimization.hip_safe_baseline import build_safe_portfolio


def event(rid, mechanism="a", graph="1", status="loss", win=False):
    return {"target": rid, "mechanism": mechanism, "graph_key": graph,
            "statuses": {"A": status}, "promote": win}


class Eligibility(unittest.TestCase):
    groups = {k: {"mechanisms": ["a", "b", "c"], "weakest": .9, "affordable": True} for k in "ABC"}
    roots = {k: k for k in groups}

    def test_initial_budgets(self):
        self.assertEqual(list(map(round_limit, (1, 3, 4, 5, 6, 8))), [6, 10, 12, 14, 16, 16])
        self.assertEqual(sum(round_limit(len(group_shapes(build_safe_portfolio(k))))
                             for k in SKELETON_CATALOG), 138)
        with self.assertRaises(ValueError):
            round_limit(0)

    def test_coverage_and_inherited_turns(self):
        a = event("A")
        self.assertEqual(set(eligible(self.groups, self.roots, [a], 2)[0]), {"B", "C"})
        self.assertEqual(set(eligible(self.groups, self.roots, [a, a], 5)[0]), {"B", "C"})
        g = {**self.groups, "D": self.groups["A"]}
        self.assertEqual(set(eligible(g, {**self.roots, "D": "A"}, [a, event("D")], 7)[0]), {"B", "C"})
        self.assertFalse(eligible(g, {**self.roots, "D": "A"}, [], 0)[0])

    def test_exact_device_graph_and_instability(self):
        a = event("A")
        h = [a, a, event("A", graph="2", status="unstable"), {"target": "A", "mechanism": "a"}]
        self.assertEqual(trend(h, "A", .9)["exhausted"], [])
        h.append(event("A", graph="2", status="flat"))
        self.assertEqual(eligible(self.groups, self.roots, h + [event("B")], 6)[0]["A"]["mechanisms"],
                         ["b", "c"])
        h.extend([event("A", "b", "3"), event("A", "b", "4")])
        self.assertEqual(eligible(self.groups, self.roots, h, 6)[1]["A"], "cooldown")
        unlock = event("B", "a", "5", "gain", True)
        self.assertTrue(trend(h + [unlock], "A", 1.1)["cooldown"])
        self.assertEqual(trend(h + [unlock], "A", .9)["thaw"], "5")
        self.assertTrue(trend(h + [unlock] + h + [unlock], "A", .9)["cooldown"])

    def test_no_legal_target(self):
        g = {k: {**v, "affordable": False} for k, v in self.groups.items()}
        self.assertEqual(eligible(g, self.roots, [], 5), ({}, {k: "budget" for k in g}))
        g = {k: {**v, "mechanisms": []} for k, v in self.groups.items()}
        self.assertFalse(eligible(g, self.roots, [], 5)[0])


class CrossDeployment(unittest.TestCase):
    def test_only_directory_prefix_may_differ(self):
        def create(root, data):
            root.mkdir()
            f = root / "sample.pt"
            f.write_bytes(data)
            doc = {"generator_sha256": "gen", "torch": "2.5.1", "cases": {
                "sample": {"input_sha256": "value", "file": str(f), "file_sha256": sha(f)}}}
            save(root / "manifest.json", doc)
            return {"generator_torch": doc["torch"], "generator_sha256": "gen", "cases": doc["cases"],
                    "manifest": str(root / "manifest.json"), "manifest_sha256": sha(root / "manifest.json")}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            a, b = create(root / "one", b"x"), create(root / "two", b"x")
            self.assertNotEqual(a["manifest_sha256"], b["manifest_sha256"])
            self.assertEqual(portable_inputs(a), portable_inputs(b))
            self.assertNotEqual(portable_inputs(a), portable_inputs(create(root / "other", b"y")))
            (root / "one/sample.pt").write_bytes(b"replacement")
            with self.assertRaises(ValueError):
                portable_inputs(a)


class Budget(unittest.TestCase):
    def test_caps_and_final_reserve(self):
        limits = Limits(8, 24, 100000, 1000, 100, 120, 50, 150)
        t = [0]
        b = Ledger(limits, clock=lambda: t[0])
        b.check_round(5, dual=True)
        for _ in range(10):
            b.window(5)
        with self.assertRaisesRegex(StopBudget, "shape_windows"):
            b.window(1)
        b.build(40)
        with self.assertRaisesRegex(StopBudget, "builds"):
            b.build(1)
        t[0] = 901
        with self.assertRaisesRegex(StopBudget, "time"):
            b.ensure()
        b.build(final=True)
        b = Ledger(limits)
        b.unknown = True
        with self.assertRaisesRegex(StopBudget, "unknown_usage"):
            b.ensure()
        b.build(final=True)
        with self.assertRaises(ValueError):
            replace(limits, seconds=20)
