"""Offline checks for the limited Q01 replay and hardware admission."""
import json
from pathlib import Path
import tempfile
import unittest

from optimization.hip_live_runner import ALLOWED_INDEX_TO_PCI, select_compute_card_from_observations
from scripts import hip_v7_qwen_baseline as q


class BaselineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_duplicate_and_missing_campaign(self):
        tasks = {q.TASK}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            q.prior_folders(self.root, tasks)
        for i in range(2):
            folder = self.root / q.TASK / f"run-v2-{i}"
            folder.mkdir(parents=True)
            (folder / "trajectory.json").touch()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            q.prior_folders(self.root, tasks)

    def test_receipt_pair_and_model_required(self):
        trajectory = {"cost_ledger": {"total_requests": 1}, "rounds": []}
        q.save(self.root / "request.json", {"model": "different"})
        with self.assertRaisesRegex(ValueError, "unmatched"):
            q.check_requests(self.root, trajectory)
        (self.root / "request-state.json").touch()
        with self.assertRaisesRegex(ValueError, "model"):
            q.check_requests(self.root, trajectory)

    def test_redirect_compares_actual_coder_request(self):
        trajectory = {"plan": {"task_key": q.TASK}, "cost_ledger": {"total_requests": 1},
                      "rounds": [{"round": 1, "regime_id": "b",
                                  "cooldown_redirect": {"requested": "a", "selected": "b"},
                                  "judge": {"target_regime_id": "a", "hypothesis": "old"}}]}
        for hypothesis, count in (("old", 1), ("new", 0)):
            folder = self.root / hypothesis / "round-1/coder"
            folder.mkdir(parents=True)
            (folder / "request-state.json").touch()
            user = {"task_key": q.TASK, "regime_id": "b", "hypothesis": hypothesis}
            q.save(folder / "request.json", {"model": q.MODEL, "messages": [{"content": json.dumps(user)}]})
            self.assertEqual(q.check_requests(self.root / hypothesis, trajectory), (1, count))

    def test_full_wall_coverage_required(self):
        row = {"shape_id": "S01", "primary_metric": "wall_group_mean_us", "wall_speedup": 2.0}
        report = {"correctness": {"status": "provisional_pass"},
                  "timing": {"status": "diagnostic_measured", "shapes": [row]}}
        self.assertEqual(q.wall_values(report, {"S01"}), {"S01": 2.0})
        with self.assertRaisesRegex(ValueError, "coverage"):
            q.wall_values(report, {"S01", "S02"})
        report["timing"]["shapes"].append(row)
        with self.assertRaisesRegex(ValueError, "coverage"):
            q.wall_values(report, {"S01", "S02"})
        report["timing"]["shapes"].pop()
        for change in ({"wall_speedup": float("nan")}, {"wall_speedup": 0},
                       {"wall_speedup": 2, "primary_metric": "event"}):
            row.update(change)
            with self.assertRaisesRegex(ValueError, "measurement"):
                q.wall_values(report, {"S01"})

    def test_report_replacement_rejected(self):
        report = self.root / "reports/evaluations/example.json"
        report.parent.mkdir(parents=True)
        q.save(report, {})
        q.save(self.root / "eval_receipt.json", {"report_path": str(report), "report_sha256": "old"})
        with self.assertRaisesRegex(ValueError, "hash"):
            q.evaluation(self.root, self.root, "", q.TASK, (), "", "")


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.devices = [{"runtime_index": i, "pci_bus_id": ALLOWED_INDEX_TO_PCI.get(i, f"model-{i}")}
                        for i in range(8)]
        self.rows = [{**device, "samples": [{"vram_total_bytes": 64 << 30,
                                             "vram_used_bytes": (60 if i >= 4 else 0) << 30,
                                             "gpu_busy_percent": 0} for _ in range(5)]}
                     for i, device in enumerate(self.devices)]

    def select(self):
        return q.admit(self.root, self.devices, self.devices, self.rows, select_compute_card_from_observations)

    def test_no_eligible_card_saves_observation_and_skips_model_cards(self):
        self.assertIsNone(self.select())
        self.assertEqual(q.read(self.root / "observations.json"), self.rows)
        with self.assertRaises(FileExistsError):
            self.select()

    def test_one_busy_sample_disqualifies_and_threshold_is_inclusive(self):
        for card in (4, 6):
            for sample in self.rows[card]["samples"]:
                sample.update(vram_used_bytes=24 << 30, gpu_busy_percent=10)
        self.rows[4]["samples"][2]["gpu_busy_percent"] = 11
        self.assertEqual(self.select()["runtime_index"], 6)

    def test_incomplete_observation_rejected(self):
        self.rows[4]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.select()


if __name__ == "__main__":
    unittest.main()
