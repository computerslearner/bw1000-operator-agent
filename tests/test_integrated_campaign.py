import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from agent import integrated_campaign
from optimization.candidates import CandidateStore


class IntegratedCampaignTests(unittest.TestCase):
    def _candidate(self, store, task="add_relu_fp16_v1"):
        source = Path(store.directory) / "input"
        source.mkdir(parents=True)
        (source / "generated.py").write_text(
            "def build(*shape, block=64, threads=64):\n    return None\n",
            encoding="utf-8",
        )
        return store.register(task, source, "generated.py")

    def test_archive_contains_candidate_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CandidateStore(Path(tmp) / "candidates")
            candidate = self._candidate(store)
            archive, digest = integrated_campaign.create_g0_archive(
                candidate.id, candidate.manifest["task_key"], Path(tmp) / "out", candidate_store=store
            )
            self.assertTrue(archive.is_file())
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), digest)
            self.assertIn("results/source_candidates", "\n".join(__import__("tarfile").open(archive).getnames()))

    def test_archive_rejects_task_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CandidateStore(Path(tmp) / "candidates")
            candidate = self._candidate(store)
            with self.assertRaisesRegex(ValueError, "task mismatch"):
                integrated_campaign.create_g0_archive(
                    candidate.id, "reduce_sum_v1", Path(tmp) / "out", candidate_store=store
                )

    def test_summary_records_reference_and_g0_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "round-0-baseline-eval").mkdir()
            (root / "final-full-eval").mkdir()
            g0_report = root / "g0-report.json"
            final_report = root / "final-report.json"
            g0_report.write_text(json.dumps({"timing": {"shapes": [
                {"shape_id": "S01", "wall_speedup": 2.0},
                {"shape_id": "S02", "wall_speedup": 4.0},
            ]}}), encoding="utf-8")
            final_report.write_text(json.dumps({"timing": {"shapes": [
                {"shape_id": "S01", "wall_speedup": 4.0},
                {"shape_id": "S02", "wall_speedup": 8.0},
            ]}}), encoding="utf-8")
            (root / "round-0-baseline-eval/eval_receipt.json").write_text(
                json.dumps({"report_path": str(g0_report)}), encoding="utf-8"
            )
            (root / "final-full-eval/eval_receipt.json").write_text(
                json.dumps({"report_path": str(final_report)}), encoding="utf-8"
            )
            (root / "trajectory.json").write_text(json.dumps({"final_candidate_id": "child"}), encoding="utf-8")
            (root / "audit_report.json").write_text(json.dumps({
                "passed": True, "promoted_regimes": ["aligned_throughput"]
            }), encoding="utf-8")
            result = integrated_campaign.summarize_hip_output(root)
            self.assertEqual(result["shapes"]["S01"]["vs_g0_speedup"], 2.0)
            self.assertEqual(result["shapes"]["S02"]["vs_reference_speedup"], 8.0)
            self.assertEqual(result["geomean_vs_g0"], 2.0)

    def test_generation_failure_does_not_start_hip_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                task="add_relu_fp16_v1", out=tmp, card=4, min_free_gib=8, max_busy=10,
                isolation_mode="host", generation_budget=1, generation_config="cfg.json",
                generation_run_id=None, arm="single_agent", rounds=1, max_repairs=0,
                model_config="model.json", model_url="", shape_spec=None,
                enforce_measurement_policy=False,
            )
            failed = {"id": "run", "status": "compile_fail", "candidate": None}
            with patch("optimization.hip_live_runner.admit_bw1000_compute_card", return_value=(
                {"runtime_index": 4, "pci_bus_id": "0000:b8:00.0"}, {}
            )), patch("agent.generation.run_bounded", return_value=failed), \
                    patch("agent.integrated_campaign.subprocess.run") as hip_run:
                self.assertEqual(integrated_campaign.run_integrated(args), 2)
                hip_run.assert_not_called()
            manifest = json.loads((Path(tmp) / "integrated_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generation_status"], "compile_fail")

    def test_delivery_is_required_before_hip_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                task="add_relu_fp16_v1", out=tmp, card=4, min_free_gib=8, max_busy=10,
                isolation_mode="host", generation_budget=1, generation_config="cfg.json",
                generation_run_id="20261224_000000_000000_abcdef", arm="single_agent", rounds=1, max_repairs=0,
                model_config="model.json", model_url="", shape_spec=None,
                enforce_measurement_policy=False,
            )
            passed = {"id": "run", "status": "provisional_pass", "candidate": "a" * 64}
            with patch("optimization.hip_live_runner.admit_bw1000_compute_card", return_value=(
                {"runtime_index": 4, "pci_bus_id": "0000:b8:00.0"}, {}
            )), patch("agent.generation.run_bounded", return_value=passed), \
                    patch("agent.generation.deliver", side_effect=RuntimeError("validation unknown")), \
                    patch("agent.integrated_campaign.subprocess.run") as hip_run:
                self.assertEqual(integrated_campaign.run_integrated(args), 2)
                hip_run.assert_not_called()
            manifest = json.loads((Path(tmp) / "integrated_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generation_status"], "validation_unknown")
            self.assertIn("validation unknown", manifest["generation_delivery_error"])

    def test_missing_responses_key_blocks_before_hip_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                task="add_relu_fp16_v1", out=tmp, card=4, min_free_gib=8, max_busy=10,
                isolation_mode="host", generation_budget=1, generation_config="cfg.json",
                generation_run_id="20261224_000000_000000_123456", arm="single_agent", rounds=1, max_repairs=0,
                model_config="model.json", model_url="", shape_spec=None,
                enforce_measurement_policy=False,
            )
            passed = {"id": "run", "status": "provisional_pass", "candidate": "a" * 64}
            with patch("optimization.hip_live_runner.admit_bw1000_compute_card", return_value=(
                {"runtime_index": 4, "pci_bus_id": "0000:b8:00.0"}, {}
            )), patch("agent.generation.run_bounded", return_value=passed), \
                    patch("agent.generation.deliver", return_value={"path": "delivery.json"}), \
                    patch("agent.integrated_campaign.create_g0_archive", return_value=(Path(tmp) / "g0.tar.gz", "0" * 64)), \
                    patch("pathlib.Path.read_text", return_value=json.dumps({"model": {"requires_openai_auth": True}})), \
                    patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False), \
                    patch("agent.integrated_campaign.subprocess.run") as hip_run:
                self.assertEqual(integrated_campaign.run_integrated(args), 2)
                hip_run.assert_not_called()
            manifest = json.loads((Path(tmp) / "integrated_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["hip_optimization_status"], "blocked_before_dispatch")


if __name__ == "__main__":
    unittest.main()
