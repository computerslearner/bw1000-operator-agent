"""F cannot follow changing scores and rejected split candidates cannot cross parents."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.hip_forge_arms import fixed_prompt, planned_steps, read_step, split_pool
from agent.hip_forge_generation import digest, save
from agent.hip_forge_roles import choices
from optimization.hip_safe_baseline import build_safe_portfolio


class Arms(unittest.TestCase):
    def test_explicit_plan_length_and_schema_agree(self):
        groups = {"a": {"details": [0], "mechanisms": ["custom_hip_patch"]}}
        for length in (2, 12, 14, 16):
            fields = planned_steps(groups, length)["required"]
            prompt = fixed_prompt(length)
            self.assertIn(f"exactly {length} steps", prompt)
            self.assertEqual(len(fields), 2*length)
            self.assertTrue(all(key in prompt for key in fields[-2:]))
            self.assertNotIn("custom_hip_patch", prompt)
        for length in (0, True, 17):
            with self.assertRaises(ValueError):
                fixed_prompt(length)

    def test_sealed_sequence_and_skips(self):
        groups = {"wide": {"details": [0]*4, "mechanisms": ["custom_hip_patch", "catalog/vec_width=8"]},
                  "tail": {"details": [0], "mechanisms": ["catalog/vec_width=1"]}}
        options = choices(groups)
        plan = planned_steps(groups, 3)["properties"]["step_01"]["enum"]
        self.assertIn("wide::split_if_legal", plan)
        self.assertNotIn("tail::split_if_legal", plan)
        steps = [{"choice": c, "hypothesis": "intent"} for c in
                 ["wide::custom_hip_patch", "wide::core_if_present", "tail::catalog/vec_width=1"]]
        context = {"arm": "F", "run_id": "test"}
        data = {"context": context, "steps": steps}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            save(path, data)
            def at(n, allowed):
                return read_step(path, digest(data), context, n, allowed)
            self.assertEqual(at(1, options)["choice"], at(1, list(reversed(options)))["choice"])
            self.assertIsNone(at(1, ["tail::catalog/vec_width=1"]))
            self.assertIsNone(at(2, options))
            self.assertEqual(at(2, options + ["wide::slot_patch/CORE"])["choice"], "wide::slot_patch/CORE")
            self.assertEqual(at(3, options)["fixed_step"], 3)
            with self.assertRaises(ValueError):
                read_step(path, "changed", context, 1, options)
            with self.assertRaises(ValueError):
                read_step(path, digest(data), {**context, "arm": "M"}, 1, options)

    def test_mixed_candidate_pool_is_not_an_installed_variant(self):
        parent = build_safe_portfolio("softmax_v1")
        item = {"target": "wide_aligned", "action": "instantiate_skeleton", "graph_key": "k",
                "parent_id": "C", "challenge": "evidence", "round": 1, "attempts": [{"source": "src"}],
                "statuses": {"L01": "flat", "L02": "gain", "M02": "loss", "L04": "gain"},
                "local_gains": ["L02", "L04"]}
        pool = split_pool(parent, {"candidate_id": "C"}, [item])
        self.assertTrue(pool["wide_aligned"])
        self.assertFalse(parent.custom_splits)
        self.assertFalse(split_pool(parent, {"candidate_id": "N"}, [item]))
        self.assertFalse(split_pool(parent, {"candidate_id": "C"}, [{**item, "local_gains": ["L04"]}]))
        taken = [dict(split_key=k) for k in pool["wide_aligned"]]
        self.assertFalse(split_pool(parent, {"candidate_id": "C"}, [item] + taken))
