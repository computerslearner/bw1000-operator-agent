import json
import tempfile
import unittest
from pathlib import Path

from agent.hardware_evidence import (bind_lineage, build_snapshot, snapshot_digest,
                                     validate_snapshot)
from agent.mechanism_catalog import catalog_for, validate_catalog_record
from agent.model_endpoint_diagnostics import generation_recovery_gate
from agent.repair_runner import (load_state, request_state, resume_report,
                                  startup_preflight, write_state, normalize_historical_state)
from analysis.recovery_dry_run import dry_run
from analysis.recovery_cost_report import report as cost_report


class RecoveryEngineeringTests(unittest.TestCase):
    def setUp(self):
        self.image = "sha256:" + "d" * 64
        self.snapshot = build_snapshot(
            run_id="run-h", pci="0000:86:00.0", image_digest=self.image,
            model="BW1000", arch="gfx936", shape="L02", dims=[1024, 1024, 1024],
            dtype="fp16", layout="contiguous", grid=[16, 16, 1], block=[64, 64],
            tile=[64, 64, 32], elements_per_thread=8, dynamic_lds_bytes=32768,
            registers={"source": "prediction", "status": "predicted", "range": [32, 128]},
            occupancy={"source": "unavailable", "status": "unknown", "value": None},
            provenance={"evidence_paths": ["evidence.json"], "evidence_sha256": {"evidence.json": "a" * 64}})

    def test_snapshot_lineage_and_prediction_boundary(self):
        validate_snapshot(self.snapshot, expected_run_id="run-h", expected_pci="0000:86:00.0")
        bound = bind_lineage(self.snapshot, {"run_id": "run-h", "candidate_id": "c",
                                             "source_hash": "b" * 64, "proposal_hash": "c" * 64})
        self.assertEqual(bound["run_id"], "run-h")
        self.assertEqual(len(snapshot_digest(self.snapshot)), 64)
        bad = json.loads(json.dumps(self.snapshot)); bad["resources"]["registers"]["status"] = "measured"
        with self.assertRaisesRegex(ValueError, "prediction marked measured"):
            validate_snapshot(bad)
        bad = json.loads(json.dumps(self.snapshot)); bad["platform"]["facts_namespace"] = "cuda5090"
        with self.assertRaisesRegex(ValueError, "CUDA"):
            validate_snapshot(bad)

    def test_catalog_is_read_only_and_shape_bound(self):
        record = catalog_for("matmul_v1", "L02", [1024, 1024, 1024])
        validate_catalog_record(record)
        self.assertEqual({x["mechanism"] for x in record["entries"]}, {"lds_reuse", "mma", "pipeline"})
        reduce = catalog_for("reduce_sum_v1", "L01", [512, 4096])
        self.assertEqual(reduce["entries"], [])
        with self.assertRaisesRegex(ValueError, "shape"):
            catalog_for("matmul_v1", "L02", [512, 4096])

    def test_state_is_resume_safe_and_unknown_never_retried(self):
        state = request_state(request_id="req-1", parent_id="F", request_sha256="a" * 64,
                              attempt=1, status="unknown", run_id="run-h")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request-state.json"
            write_state(path, state)
            self.assertEqual(load_state(path)["status"], "unknown")
        report = resume_report(state, service_gate={"real_repair_allowed": False})
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["retry"])
        failed = request_state(request_id="req-2", parent_id="F", request_sha256="b" * 64,
                               status="model_service_failure")
        self.assertEqual(resume_report(failed, service_gate={})["failure_class"], "model_service_failure")
        historical = normalize_historical_state({"status": "model_result_unknown", "error_type": "HTTPError",
                                                 "request_sha256": "c" * 64, "parent_id": "F"})
        self.assertEqual(historical["status"], "model_service_failure")

    def test_startup_and_generation_gate_are_fail_closed(self):
        gate = generation_recovery_gate(health={"schema_version": "health_response_v1", "model_health_pass": True}, generation=None)
        self.assertFalse(gate["real_repair_allowed"])
        result = startup_preflight(freeze_expected_sha256="a", freeze_actual_sha256="b",
                                   branch="codex/raw-g0-agent-study", expected_branch="codex/raw-g0-agent-study",
                                   commit="x", expected_commit="x", hardware_run_id="run-h",
                                   snapshot_run_id="run-h", service_gate=gate)
        self.assertFalse(result["passed"])

    def test_dry_run_and_cost_report_never_promote_blocked_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); config = root / "config.json"; freeze = root / "freeze"; gate = root / "gate.json"
            config.write_text("{}", encoding="utf-8"); freeze.mkdir(); (freeze / "plan.json").write_text("{}", encoding="utf-8")
            gate.write_text(json.dumps({"real_repair_allowed": False}), encoding="utf-8")
            result = dry_run(config=config, freeze=freeze, hardware=root / "missing-hardware.json", service_gate=gate)
            self.assertTrue(result["blocked"])
            self.assertEqual(result["model_requests"], 0)
            self.assertEqual(result["device_runs"], 0)
        summary = cost_report(Path.cwd())
        self.assertFalse(summary["claims"]["multi_round_gain_supported"])
        self.assertFalse(summary["claims"]["hardware_aware_model_gain_supported"])


if __name__ == "__main__":
    unittest.main()
