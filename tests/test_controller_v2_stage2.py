import hashlib
import unittest

from agent.controller_v2 import (
    bind_candidate,
    fingerprint,
    semantic_contract,
    validate_candidate,
    validate_candidate_lineage,
    validate_hardware_evidence,
)
from agent.performance_repair import (
    classify_request_failure,
    cost_record,
    early_stop,
    select_repair_parent,
)


class Stage2ControllerTests(unittest.TestCase):
    def setUp(self):
        self.semantic = semantic_contract(
            task="matmul_v1", inputs=2, outputs=1,
            shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis="K", math_ops=["multiply", "add"],
            output_writeback="C[m,n] exactly once")
        self.proposal = {
            "action": "repair", "mechanism": "lds_reuse", "route": "repair_performance",
            "shape_ids": ["L02"], "hardware_evidence_ids": ["bw1000"],
            "resource_prediction": {"source": "prediction", "waves": [1, 8],
                "threads": [64, 256], "LDS": [4096, 32768], "registers": [32, 128],
                "occupancy": [0.25, 1.0]}, "edits": [],
            "expected_schedule_delta": {"LDS": [4096, 8192], "tile": [64, 64, 32]},
            "proof_obligations": ["semantic contract unchanged", "shape guard", "correctness"],
        }
        self.hardware = {
            "pci": "0000:86:00.0", "image_digest": "sha256:" + "d" * 64,
            "shape": "L02", "dtype": self.semantic["dtype"], "grid": [16, 16, 1],
            "block": [64, 64], "tile": [64, 64, 32], "elements_per_thread": 8,
            "dynamic_shared_memory_bytes": 32768,
            "resource_prediction": {"source": "prediction", "waves": [1, 8],
                "threads": [64, 256], "LDS": [4096, 32768], "registers": [32, 128],
                "occupancy": [0.25, 1.0]},
        }

    def lineage(self):
        return {
            "operator": "matmul_v1", "shape": "L02", "dtype": self.semantic["dtype"],
            "layout": "contiguous", "parent_id": "F", "parent_source_hash": "a" * 64,
            "source_hash": "b" * 64, "proposal_hash": fingerprint(self.proposal),
            "device_pci": "0000:86:00.0", "image_digest": "sha256:" + "d" * 64,
            "controller_revision": "stage2-test",
        }

    def test_complete_lineage_is_required_and_bound_to_shape_parent_and_proposal(self):
        result = validate_candidate_lineage(
            self.lineage(), task="matmul_v1", shape="L02", semantic=self.semantic,
            proposal_hash=fingerprint(self.proposal), expected_pci="0000:86:00.0",
            expected_image_digest="sha256:" + "d" * 64)
        self.assertEqual(result["parent_id"], "F")
        with self.assertRaisesRegex(ValueError, "fields incomplete"):
            validate_candidate_lineage({"operator": "matmul_v1"}, task="matmul_v1",
                                       shape="L02", semantic=self.semantic)
        bad = self.lineage(); bad["shape"] = "L03"
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            validate_candidate_lineage(bad, task="matmul_v1", shape="L02", semantic=self.semantic)

    def test_hardware_packet_rejects_wrong_binding_and_measured_prediction(self):
        validate_hardware_evidence(self.hardware, expected_pci="0000:86:00.0",
                                   expected_image_digest="sha256:" + "d" * 64,
                                   expected_shape="L02", expected_dtype=self.semantic["dtype"])
        bad = dict(self.hardware); bad["pci"] = "0000:9e:00.0"
        with self.assertRaisesRegex(ValueError, "PCI mismatch"):
            validate_hardware_evidence(bad, expected_pci="0000:86:00.0",
                                       expected_image_digest="sha256:" + "d" * 64,
                                       expected_shape="L02", expected_dtype=self.semantic["dtype"])
        bad = dict(self.hardware); bad["resource_prediction"] = {"source": "prediction", "measured": True}
        with self.assertRaisesRegex(ValueError, "marked measured"):
            validate_hardware_evidence(bad, expected_pci="0000:86:00.0",
                                       expected_image_digest="sha256:" + "d" * 64,
                                       expected_shape="L02", expected_dtype=self.semantic["dtype"])

    def test_valid_candidate_enters_binding_but_parameter_only_and_old_hash_fail_closed(self):
        result = bind_candidate(
            proposal=self.proposal, task="matmul_v1", shape="L02",
            hardware_evidence_ids={"bw1000"}, parent_semantic=self.semantic,
            candidate_semantic=self.semantic, parent_schedule={"threads": 128},
            candidate_schedule={"threads": 128, "LDS": 8192, "tile": [64, 64, 32]},
            lineage=self.lineage(), hardware_evidence=self.hardware,
            expected_pci="0000:86:00.0", expected_image_digest="sha256:" + "d" * 64)
        self.assertEqual(result["lineage"]["parent_id"], "F")
        parameter_only = dict(self.proposal, expected_schedule_delta={"threads": [128, 256]})
        lineage = self.lineage(); lineage["proposal_hash"] = fingerprint(parameter_only)
        with self.assertRaisesRegex(ValueError, "parameter_only"):
            validate_candidate(
                proposal=parameter_only, task="matmul_v1", shape="L02",
                hardware_evidence_ids={"bw1000"}, parent_semantic=self.semantic,
                candidate_semantic=self.semantic, parent_schedule={"threads": 128},
                candidate_schedule={"threads": 256}, lineage=lineage,
                hardware_evidence=self.hardware, expected_pci="0000:86:00.0",
                expected_image_digest="sha256:" + "d" * 64)
        old = "if shape == 'L02':"
        edit = {"file": "kernel.py", "unique_anchor": old, "old_hash": "0" * 64,
                "new_text": old + "\n    pass", "expected_match_count": 1}
        bad = dict(self.proposal, edits=[edit]); lineage = self.lineage(); lineage["proposal_hash"] = fingerprint(bad)
        with self.assertRaisesRegex(ValueError, "old_hash"):
            validate_candidate(
                proposal=bad, task="matmul_v1", shape="L02", hardware_evidence_ids={"bw1000"},
                parent_semantic=self.semantic, candidate_semantic=self.semantic,
                parent_schedule={"threads": 128}, candidate_schedule={"threads": 128, "LDS": 8192},
                lineage=lineage, hardware_evidence=self.hardware, expected_pci="0000:86:00.0",
                expected_image_digest="sha256:" + "d" * 64, source=old,
                shape_dims=[1024, 1024, 1024])

    def test_parent_state_failure_classes_cost_and_early_stop(self):
        fb = {"parent_median_us": 10.0, "candidate_median_us": 20.0, "candidate": "feedback"}
        state = select_repair_parent(g0={"candidate": "G0"}, feedback=fb,
                                     frozen_f={"candidate": "F", "median_us": 9.0})
        self.assertEqual(state["repair_parent"]["candidate"], "F")
        self.assertFalse(state["feedback_can_replace_f"])
        self.assertEqual(classify_request_failure(http_status=500, stage="request"), "model_service_failure")
        self.assertEqual(classify_request_failure(error="semantic_contract_changed", stage="proposal"), "model_rejected")
        cost = cost_record(request_count=2, input_tokens=10, output_tokens=4, thinking_tokens=2,
                           service_seconds=1.5, compile_seconds=3.0, correctness_seconds=2.0,
                           performance_seconds=4.0)
        self.assertEqual(set(cost), {"request_count", "input_tokens", "output_tokens", "thinking_tokens",
                                     "service_seconds", "compile_seconds", "correctness_seconds", "performance_seconds"})
        stop = early_stop(cost=cost, request_budget=2, consecutive_failures=2,
                          service_available=False, mechanisms_seen={"lds_reuse"},
                          proposed_mechanism="lds_reuse")
        self.assertTrue(stop["stop"])
        self.assertFalse(stop["retry"])
        self.assertIn("model_service_unavailable", stop["reasons"])


if __name__ == "__main__":
    unittest.main()
