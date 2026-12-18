import hashlib
import unittest

from agent.controller_v2 import execution_schedule, fingerprint, semantic_contract
from agent.performance_repair import (
    gate, performance_feedback, repair_prompt_context, validate_feedback,
    validate_repair,
)


def p(task, mechanism, delta, *, action="repair", shape="L02", edits=None):
    return {
        "action": action, "mechanism": mechanism, "route": "repair_performance",
        "shape_ids": [shape], "hardware_evidence_ids": ["bw1000", "pair"],
        "resource_prediction": {"source": "prediction", "waves": [1, 160],
            "threads": [64, 256], "LDS": [0, 65536], "registers": [32, 160],
            "occupancy": [0.1, 1.0]},
        "edits": edits or [], "expected_schedule_delta": delta,
        "proof_obligations": ["semantic contract unchanged", "shape guard", "full correctness"],
    }


class PerformanceRepairTests(unittest.TestCase):
    def setUp(self):
        self.ln = semantic_contract(task="layernorm_compat_v1", inputs=3, outputs=1,
            shape_spec={"shape": "L02", "dims": [2048, 4096]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis=1,
            math_ops=["mean", "centered_variance", "rsqrt", "affine"],
            output_writeback="Y[row,col] exactly once")
        self.mm = semantic_contract(task="matmul_v1", inputs=2, outputs=1,
            shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis="K", math_ops=["multiply", "add"],
            output_writeback="C[m,n] exactly once")
        self.ln_feedback = performance_feedback(
            task="layernorm_compat_v1", shape="L02", pci="0000:86:00.0",
            parent_candidate="g0", candidate="bad-ln", parent_median_us=82.87384,
            candidate_median_us=318.884, reference_iqr=.00199, candidate_iqr=.00061,
            device_graph_diff={"changed_shapes": ["L02"], "graph": "changed"},
            semantic_contract_fingerprint=fingerprint(self.ln),
            execution_schedule_fingerprint="a" * 64,
            hardware_evidence_ids=["bw1000", "pair"])
        self.mm_feedback = performance_feedback(
            task="matmul_v1", shape="L02", pci="0000:86:00.0",
            parent_candidate="g0", candidate="bad-mm", parent_median_us=155.22348,
            candidate_median_us=276.1321, reference_iqr=.00085, candidate_iqr=.00179,
            device_graph_diff={"changed_shapes": ["L02"], "graph": "changed"},
            semantic_contract_fingerprint=fingerprint(self.mm),
            execution_schedule_fingerprint="b" * 64,
            hardware_evidence_ids=["bw1000", "pair"])

    def test_feedback_object_and_gate(self):
        self.assertEqual(validate_feedback(self.ln_feedback)["speedup"],
                         self.ln_feedback["parent_median_us"] / self.ln_feedback["candidate_median_us"])
        self.assertFalse(gate(self.ln_feedback["speedup"], .00199, .00061)["passed"])
        self.assertTrue(gate(1.04, .05, .08)["passed"])

    def test_same_schedule_semantic_change_and_parameter_only_rejected(self):
        parent = {"threads": 128, "tile": [32]}
        same = execution_schedule(threads=128, tile=[32])
        with self.assertRaisesRegex(ValueError, "repeated"):
            validate_repair(
                p("layernorm_compat_v1", "vectorized_load", {"vectorization": [1, 4]}),
                task="layernorm_compat_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
                parent_semantic=self.ln, candidate_semantic=self.ln,
                parent_schedule=parent, candidate_schedule={**same, "fp": "new"},
                historical_fingerprints={fingerprint({**same, "fp": "new"})}, performance=self.ln_feedback)
        with self.assertRaisesRegex(ValueError, "parameter_only"):
            validate_repair(
                p("layernorm_compat_v1", "vectorized_load", {"threads": [128, 256]}),
                task="layernorm_compat_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
                parent_semantic=self.ln, candidate_semantic=self.ln,
                parent_schedule=parent, candidate_schedule={"threads": 256},
                historical_fingerprints=set(), performance=self.ln_feedback)
        changed = dict(self.ln, reduction_axis=0)
        with self.assertRaisesRegex(ValueError, "semantic_contract_changed"):
            validate_repair(
                p("layernorm_compat_v1", "vectorized_load", {"vectorization": [1, 4]}),
                task="layernorm_compat_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
                parent_semantic=self.ln, candidate_semantic=changed,
                parent_schedule=parent, candidate_schedule={"vectorization": 4},
                historical_fingerprints=set(), performance=self.ln_feedback)

    def test_matmul_threads_only_rejected_valid_lds_and_noop(self):
        with self.assertRaisesRegex(ValueError, "threads-only"):
            validate_repair(
                p("matmul_v1", "mma", {"threads": [128, 256]}), task="matmul_v1", shape="L02",
                hardware_evidence_ids={"bw1000", "pair"}, parent_semantic=self.mm,
                candidate_semantic=self.mm, parent_schedule={"threads": 128},
                candidate_schedule={"threads": 256}, historical_fingerprints=set(),
                performance=self.mm_feedback)
        result = validate_repair(
            p("matmul_v1", "lds_reuse", {"LDS": [4096, 8192], "tile": [64, 64, 32]}),
            task="matmul_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
            parent_semantic=self.mm, candidate_semantic=self.mm,
            parent_schedule={"threads": 128}, candidate_schedule={"LDS": 8192, "tile": [64, 64, 32]},
            historical_fingerprints=set(), performance=self.mm_feedback)
        self.assertEqual(result["status"], "accepted")
        grid_result = validate_repair(
            p("matmul_v1", "pipeline", {"grid_block_tile": [128, 128, 32], "threads": 256, "wave": 64}),
            task="matmul_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
            parent_semantic=self.mm, candidate_semantic=self.mm,
            parent_schedule={"threads": 128}, candidate_schedule={"grid_block_tile": [128, 128, 32]},
            historical_fingerprints=set(), performance=self.mm_feedback)
        self.assertEqual(grid_result["status"], "accepted")
        noop = p("matmul_v1", "lds_reuse", {}, action="noop", edits=[])
        noop_result = validate_repair(
            noop, task="matmul_v1", shape="L02", hardware_evidence_ids={"bw1000", "pair"},
            parent_semantic=self.mm, candidate_semantic=self.mm,
            parent_schedule={"threads": 128}, candidate_schedule={"threads": 128},
            historical_fingerprints=set(), performance=self.mm_feedback)
        self.assertEqual(noop_result["status"], "noop")

    def test_prompt_contains_observation_refutation_prediction_stop(self):
        context = repair_prompt_context(
            feedback=self.ln_feedback, parent_semantic=self.ln,
            parent_schedule={"threads": 128}, hardware={"wave": 64, "cu": 80},
            mechanism_history=["row_cache"], current_best_f={"median_us": 32.3},
            pytorch_reference={"median_us": 255.4}, editable_anchors=[],
            operator_skill="LayerNorm vectorized load")
        for key in ("observation", "refutation", "template", "current_best_F", "pytorch_reference"):
            self.assertIn(key, context)
        self.assertIn("stop_condition", context["template"])

    def test_prompt_uses_f_as_parent_and_keeps_g0_reference(self):
        context = repair_prompt_context(
            feedback=self.ln_feedback, parent_semantic=self.ln,
            parent_schedule={"source": "F"}, hardware={"wave": 64},
            mechanism_history=["row_cache"], current_best_f={"candidate": "F"},
            pytorch_reference={"median_us": 255.4}, editable_anchors=[],
            operator_skill="LayerNorm", g0_reference={"candidate": "G0", "median_us": 82.8})
        self.assertEqual(context["parent_F"]["candidate"], "g0")
        self.assertEqual(context["G0_reference"]["candidate"], "G0")


if __name__ == "__main__":
    unittest.main()
