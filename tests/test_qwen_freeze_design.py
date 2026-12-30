from copy import deepcopy
import unittest

from scripts.plan_qwen_freeze import ARCHIVE, admission, plan, read, task_list, validate_bank


class DesignTests(unittest.TestCase):
    def test_design_is_blocked_and_balanced(self):
        d = plan(ARCHIVE)
        self.assertFalse(d["formal_performance_eligible"])
        self.assertFalse(d["start_authorized"])
        self.assertEqual(d["source_packages"], 20)
        self.assertEqual(len(d["schedule"]), 3)
        for block in d["schedule"]:
            self.assertCountEqual([t["task"] for t in block["tasks"]], task_list())
            self.assertEqual(sum(t["arm_order"][0] == "candidate" for t in block["tasks"]), 5)
        for task in task_list():
            first = {t["arm_order"][0] for b in d["schedule"] for t in b["tasks"] if t["task"] == task}
            self.assertEqual(first, {"pilot", "candidate"})
        self.assertEqual({b["task"] for b in d["blocking_observations"]}, {"reduce_sum_v1"})

    def test_missing_route_fails_even_when_summary_survives(self):
        bank = read(ARCHIVE / "bank.json")
        summary = read(ARCHIVE / "summary.json")
        del bank["tasks"]["matmul_v1"]["candidate"]["routes"]["M04"]
        with self.assertRaises(ValueError):
            validate_bank(bank, summary)
        summary = deepcopy(summary)
        summary["edge"]["main"]["mixed"]["n"] = 9
        self.assertIn("matmul_v1", [b["task"] for b in admission(summary)])
