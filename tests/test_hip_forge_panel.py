"""The panel keeps missingness, absolute wall costs and exposure to B distinct."""
from copy import deepcopy
from unittest import TestCase

from agent.hip_forge_generation import digest
from agent.hip_forge_protocol import arms, cohort
from analysis.hip_forge_panel import compare_pair, panel, ratio
from optimization.shape_registry import task_shapes


def fixtures():
    cfg = cohort()
    init, searches, refs = [], [], []
    for task, place in cfg["tasks"].items():
        ids = [r["shape_id"] for r in task_shapes(task)]
        b = {"wall": dict.fromkeys(ids, 1.5), "full_call_us": dict.fromkeys(ids, 10.),
             "environment": {"pci": place["pci"], "input_hash": "same", "environment_id": "env"}}
        refs.append(dict(task=task, commit="frozen", stages={"eight": b, "final": b}))
        for i in range(3):
            base = dict(b, task=task, index=i, cohort=digest(cfg), commit="frozen", pci=place["pci"],
                        formal_performance_eligible=False, initial="x", profile_hash="h",
                        seconds=10., model_seconds=2., calls=1, tokens=32, truncations=0)
            init.append(dict(base, first=True, candidate="c", origin="C0"))
            for label in arms(cfg, task, i):
                searches.append(dict(base, origin="C0", anchor="c", eligible=True, release=True, arm=label,
                                     prefix_us=b["full_call_us"], prefix=b["wall"], rounds=[],
                                     plan="sealed" if label == "F" else None,
                                     full_call_us=dict.fromkeys(ids, 8. if label == "M" else 12.)))
    return init, searches, refs


class Panel(TestCase):
    def test_costs_and_absolute_times_not_pytorch_ratio(self):
        init, searches, refs = fixtures()
        p = panel(init, searches, refs)
        self.assertEqual(len(p["paired"]), 24)
        self.assertAlmostEqual(p["paired"][0]["final"], 1.5)
        self.assertAlmostEqual(p["distribution"]["vs_v7"]["median"], 1.25)
        self.assertEqual(p["generation_cost_once"]["calls"], 30)
        self.assertEqual(p["search_cost"]["calls"], 54)
        self.assertTrue(p["meets_development_gates"])
        self.assertFalse(p["formal_performance_eligible"])
        self.assertEqual(p["distribution"]["hit"]["median"], 100)

    def test_truncated_fixed_plan_keeps_observation_and_cost_outside_execution_pairs(self):
        init, trials, refs = fixtures()
        f = next(r for r in trials if r["arm"] == "F")
        f.update(plan=None, prefix_us=None, prefix=None, rounds=[dict(round=1, promote=False, attempts=0,
                 reasons=["model:truncated"], submitted=0, compiled_trials=0, compiled=False, correct=False,
                 retained=[])])
        result = panel(init, trials, refs)
        first = next(row for row in result["paired"] if row["status"] == "no_fixed_plan")
        self.assertAlmostEqual(first["final"], 1.5)
        self.assertEqual(first["other_calls"], 1)
        self.assertFalse(result["conditions"]["consistent_arms"])
        f["rounds"][0]["action"] = "custom_hip_patch"
        with self.assertRaisesRegex(ValueError, "without a locked plan"):
            panel(init, trials, refs)

    def test_missing_points_and_mismatched_origin(self):
        init, searches, refs = fixtures()
        for broken in (searches[:-1], [*searches, searches[-1]]):
            with self.assertRaisesRegex(ValueError, "missing or duplicated"):
                panel(init, broken, refs)
        tests = deepcopy(searches)
        tests[0]["anchor"] = "other"
        with self.assertRaisesRegex(ValueError, "common generation"):
            panel(init, tests, refs)
        tests = deepcopy(searches)
        tests[0].update(prefix_us=None, prefix=None, release=False)
        p = panel(init, tests, refs)
        self.assertTrue(p["draws"][0]["missing_prefix"])
        self.assertNotIn("prefix", p["draws"][0])
        self.assertFalse(p["meets_development_gates"])
        with self.assertRaisesRegex(ValueError, "partial geometries"):
            ratio({"a": 1}, {"b": 1})

    def test_recovered_is_not_autonomous(self):
        init, searches, refs = fixtures()
        failed_key = cohort()["core"][0]
        for a in init:
            if a["task"] == failed_key and a["index"] < 2:
                a.update(origin="B", first=False, candidate="B")
        for a in searches:
            if a["task"] == failed_key and a["index"] < 2:
                a.update(origin="B", eligible=False, candidate="B", prefix=None, prefix_us=None)
        p = panel(init, searches, refs)
        self.assertEqual(p["initial_counts"][failed_key], 1)
        self.assertNotIn(failed_key, p["common"])
        self.assertEqual(p["draws"][0]["shapes"], 100)
        self.assertNotIn("vs_initial", p["draws"][0])
        self.assertEqual(p["common_draws"][0]["shapes"], 90)
        self.assertFalse(p["conditions"]["autonomous"])
        self.assertEqual(sum(k["status"] == "no_common_C0" for k in p["paired"]), 4)

    def test_pair_requires_same_snapshot_and_incomplete_windows_are_explicit(self):
        _, trials, _ = fixtures()
        m, k = trials[:2]
        with self.assertRaisesRegex(ValueError, "unmatched"):
            compare_pair(m, dict(k, profile_hash="foreign"))
        self.assertIsNone(compare_pair(m, dict(k, prefix_us=None))["eight"])
