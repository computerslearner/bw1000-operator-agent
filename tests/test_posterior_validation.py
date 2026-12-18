import unittest

from agent.controller_v2 import semantic_contract
from agent.posterior_validation import validate_model_proposal


class PosteriorValidationTests(unittest.TestCase):
    def setUp(self):
        self.semantic = semantic_contract(task="matmul_v1", inputs=2, outputs=1,
            shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis="K", math_ops=["multiply", "add"],
            output_writeback="C[m,n] exactly once")
        self.base = {
            "action": "repair", "mechanism": "lds_reuse", "route": "repair_performance",
            "shape_ids": ["L02"], "hardware_evidence_ids": ["bw1000"],
            "resource_prediction": {"source": "prediction", "waves": [1, 4], "threads": [64, 128],
                "LDS": [0, 32768], "registers": [32, 96], "occupancy": [0.25, 1.0]},
            "edits": [{"file": "k.py", "unique_anchor": "anchor", "old_hash": "a" * 64,
                       "new_text": "replacement", "expected_match_count": 1}],
            "expected_schedule_delta": {"LDS": [4096, 8192]},
            "proof_obligations": ["shape guard", "correctness"],
            "parent_id": "F", "parent_source_hash": "b" * 64,
            "semantic_contract": self.semantic,
            "execution_schedule": {"threads": 128, "LDS": 8192},
        }

    def test_valid_proposal_is_admitted_only_after_posterior_checks(self):
        result = validate_model_proposal(self.base, task="matmul_v1", shape="L02",
            allowed_mechanisms={"lds_reuse", "mma"}, parent_id="F", parent_source_hash="b" * 64,
            parent_semantic=self.semantic, parent_schedule={"threads": 128},
            hardware_evidence_ids={"bw1000"})
        self.assertEqual(result["status"], "model_admitted_to_binding")
        self.assertEqual(result["generation_source"], "model")

    def test_invalid_parent_shape_resource_edit_semantics_and_forbidden_api_reject(self):
        cases = []
        value = dict(self.base); value["parent_id"] = "wrong"; cases.append((value, "parent hash"))
        value = dict(self.base); value["shape_ids"] = ["L03"]; cases.append((value, "shape"))
        value = dict(self.base); value["resource_prediction"] = {"waves": [1, 2]}; cases.append((value, "resource"))
        value = dict(self.base); value["edits"] = [{}]; cases.append((value, "edit"))
        value = dict(self.base); value["semantic_contract"] = dict(self.semantic, reduction_axis="M"); cases.append((value, "semantic"))
        value = dict(self.base); value["edits"] = [{**self.base["edits"][0], "new_text": "exec('bad')"}]; cases.append((value, "forbidden"))
        for value, label in cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    validate_model_proposal(value, task="matmul_v1", shape="L02",
                        allowed_mechanisms={"lds_reuse"}, parent_id="F", parent_source_hash="b" * 64,
                        parent_semantic=self.semantic, parent_schedule={"threads": 128},
                        hardware_evidence_ids={"bw1000"})

    def test_transport_success_is_not_a_candidate_performance_claim(self):
        self.assertEqual(validate_model_proposal({"action": "noop", "proof_obligations": ["stop"]},
                         task="matmul_v1", shape="L02", allowed_mechanisms={"lds_reuse"},
                         parent_id="F", parent_source_hash="b" * 64,
                         parent_semantic=self.semantic, parent_schedule={"threads": 128},
                         hardware_evidence_ids={"bw1000"})["status"], "stop")


if __name__ == "__main__": unittest.main()
