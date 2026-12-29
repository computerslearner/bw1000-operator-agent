import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_qwen_stability import ablation, observation, replay


class AuditTests(unittest.TestCase):
    def test_missing_is_not_a_failed_run(self):
        with tempfile.TemporaryDirectory() as td:
            result = ablation(Path(td), "softmax_v1")
            self.assertEqual(result["off"]["present"], 0)
            self.assertIsNone(result["off"]["observed_mean"])
            self.assertIsNone(result["paired_geomean"])

    def test_cross_arm_sibling_cannot_override_seed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arm, speed in (("skill_off", 2), ("skill_on", 9)):
                p = root / "ablation/silu_fp16_dev_v1/seed101" / arm / "seed101-a1"
                p.mkdir(parents=True)
                plan = dict(task_key="silu_fp16_dev_v1", skill_memory_mode="off", seed=101,
                            device_index=5, device_pci="0000:b8:00.0", arm="full_isa_pmc",
                            regime_mode="prior", enable_extended_catalog=False)
                summary = dict(geomean_opt_vs_pytorch=speed)
                (p/"campaign_plan.json").write_text(json.dumps(plan))
                (p/"trajectory.json").write_text(json.dumps(dict(plan=plan, summary=summary)))
                (p/"audit.json").write_text(json.dumps(dict(verdict="PASS", summary=summary)))
            self.assertEqual(ablation(root, "silu_fp16_dev_v1")["off"]["observed_mean"], 2)
            with self.assertRaises(ValueError):
                observation(p, "silu_fp16_dev_v1", "on_stagnation", 101)

    def test_only_prior_failures_for_same_regime_count(self):
        rounds = [dict(round=i, regime_id=r, attempts=[{"kept": i == 4}])
                  for i, r in enumerate("aabaa", 1)]
        data = dict(rounds=rounds, cost_ledger={"gate3_promoted": 1})
        self.assertEqual(replay(data)["eligible"], [{"round": 4, "regime": "a"}])
        data["cost_ledger"]["gate3_promoted"] = 0
        with self.assertRaises(ValueError):
            replay(data)
