import hashlib
import unittest

from agent.controller_v2 import (
    aggregate_metrics,
    apply_exact_edits,
    classify_failure,
    execution_schedule,
    fingerprint,
    has_shape_guard,
    semantic_contract,
    stable_edit,
    validate_proposal,
)
from agent.feedback_v2 import prompt_context, request_schema


EVIDENCE = {"bw1000-snapshot", "g0-profile", "device-graph"}


def proposal(task, mechanism, *, shape="L02", route="exploration", edits=None,
             delta=None):
    return {
        "action": "proposal",
        "mechanism": mechanism,
        "route": route,
        "shape_ids": [shape],
        "hardware_evidence_ids": ["bw1000-snapshot", "g0-profile"],
        "resource_prediction": {
            "source": "prediction", "waves": [1, 2], "threads": [64, 128],
            "LDS": [0, 32768], "registers": [32, 128], "occupancy": [0.25, 1.0],
        },
        "edits": edits or [],
        "expected_schedule_delta": delta or {"tile": "64x64"},
        "proof_obligations": ["full correctness", "same-PCI pair"],
    }


class ProposalV2Tests(unittest.TestCase):
    def setUp(self):
        self.ln = semantic_contract(
            task="layernorm_compat_v1", inputs=3, outputs=1,
            shape_spec={"shape": "L02", "dims": [2048, 4096]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="row_major", reduction_axis=1,
            math_ops=["mean", "centered_variance", "rsqrt", "affine"],
            output_writeback="Y[row,col] exactly once",
        )
        self.mm = semantic_contract(
            task="matmul_v1", inputs=2, outputs=1,
            shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="row_major", reduction_axis="K",
            math_ops=["multiply", "add"], output_writeback="C[m,n] exactly once",
        )

    def test_valid_layernorm_blind_and_matmul_feedback(self):
        ln_schedule = execution_schedule(tile=[4096], wave=64, block=64, grid=[2048, 1, 1],
                                          vectorization=4, lds=32768, pipeline=2,
                                          registers=[48, 72], launch={"threads": 64})
        result = validate_proposal(
            proposal("layernorm_compat_v1", "row_cache", shape="L02", route="measurement"),
            task="layernorm_compat_v1", shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
            parent_semantic=self.ln, candidate_semantic=self.ln,
            parent_schedule={"tile": [4096], "threads": 64}, candidate_schedule=ln_schedule)
        self.assertEqual(result["semantic_contract_fingerprint"], fingerprint(self.ln))

        mm_schedule = execution_schedule(tile=[64, 64, 16], wave=64, block=[64, 64],
                                         grid=[16, 16, 1], lds=32768, mma="mfma",
                                         pipeline=2, registers=[64, 96], launch={"threads": 128})
        result = validate_proposal(
            proposal("matmul_v1", "mma", shape="L02"),
            task="matmul_v1", shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
            parent_semantic=self.mm, candidate_semantic=self.mm,
            parent_schedule={"tile": [32, 32, 16]}, candidate_schedule=mm_schedule)
        self.assertEqual(result["semantic_contract_fingerprint"], fingerprint(self.mm))

    def test_schedule_change_is_allowed_but_semantic_change_rejected(self):
        parent_schedule = {"tile": [32, 32, 16], "threads": 64}
        candidate_schedule = {"tile": [64, 64, 16], "threads": 128}
        validate_proposal(
            proposal("matmul_v1", "tile"), task="matmul_v1", shape_ids={"L02"},
            hardware_evidence_ids=EVIDENCE, parent_semantic=self.mm,
            candidate_semantic=dict(self.mm), parent_schedule=parent_schedule,
            candidate_schedule=candidate_schedule)
        changed = dict(self.mm, reduction_axis="M")
        with self.assertRaisesRegex(ValueError, "semantic_contract_changed"):
            validate_proposal(
                proposal("matmul_v1", "tile"), task="matmul_v1", shape_ids={"L02"},
                hardware_evidence_ids=EVIDENCE, parent_semantic=self.mm,
                candidate_semantic=changed, parent_schedule=parent_schedule,
                candidate_schedule=candidate_schedule)

    def test_invalid_import_nonunique_and_unknown_api_are_rejected(self):
        old = "for i in T.Parallel(64)"
        edit = {"file": "kernel.py", "unique_anchor": old,
                "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                "new_text": "import_source('bad')", "expected_match_count": 1}
        with self.assertRaisesRegex(ValueError, "forbidden"):
            validate_proposal(
                proposal("matmul_v1", "tile", edits=[edit]), task="matmul_v1",
                shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
                parent_semantic=self.mm)
        with self.assertRaisesRegex(ValueError, "duplicate edit anchor"):
            validate_proposal(
                proposal("matmul_v1", "tile", edits=[
                    {"file": "k", "unique_anchor": old,
                     "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                     "new_text": "A", "expected_match_count": 1},
                    {"file": "k", "unique_anchor": old,
                     "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                     "new_text": "B", "expected_match_count": 1},
                ]), task="matmul_v1", shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
                parent_semantic=self.mm)

    def test_execution_word_is_not_confused_with_exec_identifier(self):
        edit = {
            "file": "kernel.py", "unique_anchor": "old",
            "old_hash": hashlib.sha256(b"old").hexdigest(),
            "new_text": "# execution schedule\nvalue = 1",
            "expected_match_count": 1,
        }
        validate_proposal(
            proposal("matmul_v1", "tile", edits=[edit]), task="matmul_v1",
            shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
            parent_semantic=self.mm)
        bad = dict(edit, new_text="exec(value)")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            validate_proposal(
                proposal("matmul_v1", "tile", edits=[bad]), task="matmul_v1",
                shape_ids={"L02"}, hardware_evidence_ids=EVIDENCE,
                parent_semantic=self.mm)

    def test_exact_edit_and_failure_metrics(self):
        old = "threads = 64"
        edit = {"file": "kernel.py", "unique_anchor": old,
                "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                "new_text": "threads = 128", "expected_match_count": 1}
        self.assertEqual(apply_exact_edits("x\nthreads = 64\ny", [edit]),
                         "x\nthreads = 128\ny")
        self.assertEqual(classify_failure("apply", "semantic_contract_changed"), "model_rejected")
        self.assertEqual(classify_failure("preflight", "forbidden API or import: import_source"), "model_rejected")
        self.assertEqual(classify_failure("compile", "device compile failed"), "compile")
        stats = aggregate_metrics([
            {"mechanism": "row_cache", "entered_compile": True, "entered_timing": True,
             "correctness": "provisional_pass", "valid_proposal": True, "gain": True,
             "input_tokens": 10, "output_tokens": 5, "request_seconds": 1.5},
            {"mechanism": "tile", "failure_class": "model_rejected", "valid_proposal": False,
             "input_tokens": 4, "output_tokens": 2, "request_seconds": 0.5},
        ])
        self.assertEqual(stats["candidate_entered_compile_rate"], 0.5)
        self.assertEqual(stats["unique_mechanism_count"], 2)
        self.assertEqual(stats["model_rejection_rate"], 0.5)
        self.assertEqual(stats["input_tokens"], 14)

    def test_anchor_hash_uniqueness_and_shape_guard(self):
        anchor = "with T.Kernel(M, threads=threads) as row:"
        with self.assertRaisesRegex(ValueError, "uniquely"):
            stable_edit(anchor + "\n" + anchor, anchor=anchor, replacement="replacement")
        edit = stable_edit(anchor, anchor=anchor, replacement="with T.Kernel(M, threads=256) as row:")
        with self.assertRaisesRegex(ValueError, "old_hash"):
            apply_exact_edits(anchor, [{**edit, "old_hash": "0" * 64}])
        with self.assertRaisesRegex(ValueError, "match count"):
            apply_exact_edits(anchor + "\n" + anchor, [edit])
        self.assertFalse(has_shape_guard("def build(*shape_axes):\n    return 1", [1024, 1024, 1024]))
        self.assertTrue(has_shape_guard("if tuple(shape_axes) == (1024, 1024, 1024):", [1024, 1024, 1024]))

    def test_matmul_schedule_only_repair_has_unique_context_and_changes_only_launch(self):
        anchor = "with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=threads) as (bx, by):"
        replacement = "with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=256) as (bx, by):"
        source = "def op():\n    " + anchor + "\n    pass\n"
        edit = stable_edit(anchor, anchor=anchor, replacement=replacement)
        changed = apply_exact_edits(source, [edit])
        self.assertIn("threads=256", changed)
        self.assertIn("T.ceildiv(M, block_m)", changed)
        self.assertEqual(source.count(anchor), 1)

    def test_feedback_context_separates_semantics_and_schedule(self):
        packet = prompt_context(
            task="layernorm_compat_v1", shape="L02", dims=[2048, 4096], arm="feedback",
            semantic=self.ln, schedule={"tile": [4096], "wave": 64},
            hardware={"wave": 64, "cu": 80, "lds_limit": 65536,
                      "static_mmac": {"status": "unknown"}},
            operator_skill="row statistics, cache reuse and centered FP32 variance",
            history=[{"round": 1, "failure_class": "compile", "compile_line": 12,
                      "device_graph_diff": "changed"}], mechanisms_seen=["row_cache"],
            bottleneck={"full_call_us": 19.2, "iqr": 0.04},
            editable_anchors=[{"id": "launch-1", "file": "kernel.py", "old_hash": "a" * 64}])
        self.assertEqual(packet["contract_instruction"],
                         "execution_schedule may change; semantic_contract must remain identical")
        self.assertIn("parent_semantic_contract", packet)
        self.assertIn("parent_execution_schedule", packet)
        self.assertEqual(packet["editable_anchors"][0]["id"], "launch-1")
        self.assertNotIn("editable_body", packet)
        self.assertEqual(set(request_schema()["required"]), {
            "action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
            "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations"})


if __name__ == "__main__":
    unittest.main()
