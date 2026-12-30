"""Regression tests for planned denominators and the formal start barrier."""
from copy import deepcopy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.audit_freeze_admission import ARCHIVE, audit
from scripts.stage_freeze_admission import SCOPES, adjudicate, control_result, sentinels
from scripts.qwen_portfolios import ARMS, task_list


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.data = {}
        for task in task_list():
            self.data[task] = {
                "measurements": {scope: {arm: {"status": "passed", "metrics": {
                    "shapes": {f"id{i}": {"vs_pytorch": 2.0} for i in range(count)}}}
                    for arm in ARMS} for scope, count in (("main", 10), ("regression", 2))},
                "controls": {sid: {"passes": True} for sid in sentinels(task)},
            }

    def test_five_shapes_below_target_can_pass_screen(self):
        task = self.data["reduce_sum_v1"]
        main = task["measurements"]["main"]["candidate"]["metrics"]["shapes"]
        for sid in list(main)[:5]:
            main[sid]["vs_pytorch"] = 1.49
        result = adjudicate(self.data)
        self.assertEqual(result["candidate"]["main"]["ge_1_5"], 95)
        self.assertTrue(result["full_known_confirmation_ready"])
        self.assertFalse(result["formal_performance_eligible"])
        main["id5"]["vs_pytorch"] = 1.49
        self.assertFalse(adjudicate(self.data)["full_known_confirmation_ready"])

    def test_numeric_failure_and_missing_control_block(self):
        for scope in SCOPES:
            data = deepcopy(self.data)
            data["reduce_sum_v1"]["measurements"][scope]["candidate"] = {"status": "failed"}
            result = adjudicate(data)
            self.assertFalse(result["screening_pass"])
            if scope == "main":
                self.assertEqual(result["candidate"]["main"]["measured"], 90)
                self.assertEqual(result["candidate"]["main"]["planned"], 100)
        self.data["reduce_sum_v1"]["controls"] = {}
        result = adjudicate(self.data)
        self.assertTrue(result["screening_pass"])
        self.assertFalse(result["full_known_confirmation_ready"])

    def test_control_reads_both_sides_of_the_pair(self):
        leaf = {"speedup": 1.0, "reference": {"relative_iqr": 0.039}, "candidate": {"relative_iqr": 0.041}}
        windows = [{"label": f"control-{i}", "summary": {"shapes": {"L04": leaf}}} for i in (1, 2)]
        self.assertFalse(control_result(windows, ("L04",))["L04"]["passes"])

    def test_archived_admission_audit_and_tamper_guard(self):
        actual = audit(ARCHIVE)
        self.assertEqual(actual["full_evaluations"], 40)
        self.assertEqual(actual["paired_controls"], 24)
        self.assertTrue(actual["verdict"]["screening_pass"])
        self.assertFalse(actual["verdict"]["full_known_confirmation_ready"])
        self.assertFalse(actual["verdict"]["formal_performance_eligible"])
        self.assertEqual(actual["verdict"]["unstable_or_missing_controls"], [["silu_fp16_dev_v1", "L04"]])
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / "archive"
            shutil.copytree(ARCHIVE, copy_dir)
            sample_path = copy_dir / "silu_fp16_dev_v1" / "controls" / "samples.json"
            payload = json.loads(sample_path.read_text(encoding="utf-8"))
            payload["control-2"]["L04"]["reference"]["wall_group_mean_us"][0] += 1.0
            sample_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                audit(copy_dir)


if __name__ == "__main__":
    unittest.main()
