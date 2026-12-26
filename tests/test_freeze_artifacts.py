import json
import tempfile
import unittest
from pathlib import Path

from runner.contract import ROOT
from scripts.freeze_paired_agent_experiment import freeze, validate as validate_protocol
from scripts.validate_development_freeze import validate as validate_release


class FreezeArtifactTests(unittest.TestCase):
    def test_protocol_has_fixed_arms_and_equal_candidate_slots(self):
        config = json.loads((ROOT / "configs/paired_agent_freeze_v1.json").read_text(encoding="utf-8"))
        validate_protocol(config)
        self.assertEqual(set(config["arms"]), {"fixed", "blind_single_g0", "feedback_single_g0", "diverse_recovery"})
        self.assertEqual({arm["candidate_slots"] for arm in config["arms"].values()}, {4})

    def test_freeze_record_is_explicitly_pending_and_reproducible(self):
        config = ROOT / "configs/paired_agent_freeze_v1.json"
        with tempfile.TemporaryDirectory() as folder:
            record_path = freeze(config, Path(folder) / "experiment-freeze.json")
            record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "protocol_frozen_pending_execution")
        self.assertFalse(record["execution"]["model_dispatched"])
        self.assertFalse(record["execution"]["post_hoc_reopen_allowed"])
        self.assertEqual(len(record["source_hashes"]), 14)
        self.assertEqual(record["protocol"]["model"]["seeds"], [11, 23, 37])
        self.assertEqual(record["shape_binding"]["version"], "paired-agent-holdout-v1")
        self.assertEqual(len(record["shape_binding"]["tasks"]), 3)
        self.assertTrue(all(len(row["shape_ids"]) == 2 for row in record["shape_binding"]["tasks"].values()))

    def test_development_release_retains_blockers_and_source_binding(self):
        preflight_path = ROOT / "tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-optimization-round2/final-preflight/development-freeze-preflight.json"
        record = validate_release(json.loads(preflight_path.read_text(encoding="utf-8")), preflight_path)
        self.assertEqual(record["status"], "development_freeze_candidate")
        self.assertFalse(record["formal_performance_eligible"])
        self.assertEqual(record["coverage"]["shape_count_per_window"], 100)
        self.assertEqual(record["coverage"]["strict_pass_windows"], 2)
        self.assertIn("official_isolated_release_image", record["blockers"])
        self.assertIn("device_package_gfx936_audit", record["blockers"])
        self.assertEqual(len(record["source_files"]), 10)


if __name__ == "__main__":
    unittest.main()
