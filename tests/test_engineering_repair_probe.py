import unittest

from analysis.engineering_repair_probe import request_body, schema, validate_generated_proposal
from agent.schema_compat import compatibilize_schema, validate_proposal_contract, validate_schema_compat


class EngineeringRepairProbeTests(unittest.TestCase):
    def proposal(self):
        return {
            "action": "repair", "mechanism": "reduction_mapping", "route": "repair_performance",
            "shape_ids": ["L02"], "hardware_evidence_ids": ["BW1000"],
            "resource_prediction": {
                "source": "prediction", "waves": [1, 2], "threads": [64, 128],
                "LDS": [0, 32768], "registers": [32, 128], "occupancy": [0.25, 1.0],
            },
            "edits": [{"file": "kernel.py", "unique_anchor": "anchor", "old_hash": "a" * 64,
                       "new_text": "replacement", "expected_match_count": 1}],
            "expected_schedule_delta": {"threads": 64}, "proof_obligations": ["correctness"],
            "semantic_contract": {"task": "layernorm_compat_v1", "shape": "L02"},
            "execution_schedule": {"threads": 64}, "lineage": {"parent_id": "F"},
            "hardware_evidence": {"pci": "0000:86:00.0"}, "shape_guard": {"dims": [2048, 4096]},
        }

    def test_nested_edit_and_resource_source_are_fail_closed(self):
        validate_generated_proposal(self.proposal(), "layernorm_compat_v1")
        bad = self.proposal(); bad["edits"] = [{}]
        with self.assertRaisesRegex(ValueError, "edit schema"):
            validate_generated_proposal(bad, "layernorm_compat_v1")
        bad = self.proposal(); bad["resource_prediction"] = {"resource_source": "prediction"}
        with self.assertRaisesRegex(ValueError, "resource_prediction"):
            validate_generated_proposal(bad, "layernorm_compat_v1")

    def test_probe_request_schema_is_xgrammar_compatible_and_keeps_contract(self):
        for task in ("layernorm_compat_v1", "matmul_v1"):
            fixed, _ = compatibilize_schema(schema(task))
            validate_schema_compat(fixed)
            validate_proposal_contract(fixed)
            self.assertIn("parent_candidate_hash", request_body({"name": "m"}, task, "req")["messages"][1]["content"])
            prediction = fixed["properties"]["resource_prediction"]
            self.assertEqual(set(prediction["required"]), {"source", "waves", "threads", "LDS", "registers", "occupancy"})
            edit = fixed["properties"]["edits"]["items"]
            self.assertTrue({"file", "unique_anchor", "old_hash", "new_text", "expected_match_count"}.issubset(edit["required"]))


if __name__ == "__main__":
    unittest.main()
