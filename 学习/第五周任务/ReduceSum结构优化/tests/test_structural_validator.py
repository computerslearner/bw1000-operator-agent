"""Unit tests for Week 5 ReduceSum structural validator and fingerprint dedup."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1] / "harness_v5"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))


PARENT_SOURCE = '''"""HCU FP32 row-sum baseline."""
import torch
import tilelang
import tilelang.language as T

def build(m, n, *, block=256, threads=128):
    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n, block)):
                for lane in T.Parallel(block):
                    column = tile * block + lane
                    if column < n:
                        partial[lane] += X[row, column]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
'''

VALID_PROPOSAL = {
    "parent_evidence_ids": ["monday_parent_baselines", "pmc_reduce_R07"],
    "bottleneck_hypothesis": "R07 launches only 4 blocks on 80 CUs; splitting long rows across blocks increases CU utilization.",
    "expected_metric_change": "R07 kernel_us decreases; verify full-call wall with temp buffer + second launch.",
    "falsification": "If R07 full-call wall stays flat or R05/R06 regresses, revert to parent.",
    "mechanism_family": "multi_block_split",
}

REGISTERED_EVIDENCE = {"monday_hardware_snapshot", "monday_parent_baselines", "pmc_reduce_R07"}


class StructuralValidatorTests(unittest.TestCase):
    def test_missing_or_unknown_evidence_id_is_rejected(self):
        import structural_validator as sv

        bad = {**VALID_PROPOSAL, "parent_evidence_ids": ["nonexistent_id"]}
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, PARENT_SOURCE, bad, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("evidence" in e.lower() for e in errs))

    def test_thread_or_block_only_change_is_rejected(self):
        import structural_validator as sv

        only_threads = PARENT_SOURCE.replace("block=256, threads=128", "block=1024, threads=1024")
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, only_threads, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("thread_or_block_only_change" in e for e in errs))

    def test_parameter_shadowing_is_rejected(self):
        import structural_validator as sv

        shadowed = PARENT_SOURCE.replace(
            "with T.Kernel(m, threads=threads) as row:",
            "with T.Kernel(m, threads=threads) as row:\n            threads = 256",
        )
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, shadowed, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("parameter_shadowing" in e for e in errs))

    def test_multi_lane_same_slot_write_is_rejected(self):
        import structural_validator as sv

        bad_write = PARENT_SOURCE.replace(
            "partial[lane] += X[row, column]",
            "partial[0] += X[row, column]",
        )
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, bad_write, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("multi_lane_same_slot_write" in e for e in errs))

    def test_missing_tail_guard_is_rejected(self):
        import structural_validator as sv

        no_tail = PARENT_SOURCE.replace(
            "if column < n:\n                        partial[lane] += X[row, column]",
            "partial[lane] += X[row, column]",
        )
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, no_tail, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("missing_tail_guard" in e for e in errs))

    def test_valid_structural_change_passes_and_fingerprint_detects_equivalent_hip(self):
        import structural_validator as sv

        structural_candidate = '''"""Two-stage split-K ReduceSum for long rows."""
import torch
import tilelang
import tilelang.language as T

def build(m, n, *, block=256, threads=128):
    splits = 16 if (m <= 16 and n >= 8192) else 1
    if splits == 1:
        @T.prim_func
        def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
            with T.Kernel(m, threads=threads) as row:
                partial = T.alloc_fragment((block,), "float32")
                total = T.alloc_fragment((1,), "float32")
                T.clear(partial)
                for tile in T.serial(T.ceildiv(n, block)):
                    for lane in T.Parallel(block):
                        column = tile * block + lane
                        if column < n:
                            partial[lane] += X[row, column]
                T.reduce_sum(partial, total, dim=0)
                Y[row, 0] = total[0]
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})

    chunk = (n + splits - 1) // splits
    @T.prim_func
    def stage1(X: T.Tensor((m, n), "float32"), P: T.Tensor((m, splits), "float32")):
        with T.Kernel(m, splits, threads=threads) as (row, sp):
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            base = sp * chunk
            for tile in T.serial(T.ceildiv(chunk, block)):
                for lane in T.Parallel(block):
                    column = base + tile * block + lane
                    if column < n and (tile * block + lane) < chunk:
                        partial[lane] += X[row, column]
            T.reduce_sum(partial, total, dim=0)
            P[row, sp] = total[0]

    @T.prim_func
    def stage2(P: T.Tensor((m, splits), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=64) as row:
            acc = T.alloc_fragment((splits,), "float32")
            out = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(splits):
                acc[lane] = P[row, lane]
            T.reduce_sum(acc, out, dim=0)
            Y[row, 0] = out[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    k1 = tilelang.compile(stage1, target={"kind": "hcu", "mcpu": arch})
    k2 = tilelang.compile(stage2, target={"kind": "hcu", "mcpu": arch})
    def run(x, y):
        tmp = torch.empty((m, splits), device=x.device, dtype=torch.float32)
        k1(x, tmp)
        k2(tmp, y)
    return run
'''
        ok, errs, info = sv.validate_week5_proposal(
            PARENT_SOURCE, structural_candidate, VALID_PROPOSAL, REGISTERED_EVIDENCE
        )
        self.assertTrue(ok, f"Expected pass, got errors: {errs}")
        self.assertTrue(info["structural_change_detected"])

        fp1 = sv.compute_compiled_fingerprint("extern __global__ void k() {}", {"grid": [4, 1, 1], "block": [128, 1, 1]}, "src_v1")
        fp2 = sv.compute_compiled_fingerprint("extern __global__ void k() {}", {"grid": [4, 1, 1], "block": [128, 1, 1]}, "src_v2_comment")
        self.assertEqual(fp1["device_code_sha256"], fp2["device_code_sha256"])
        self.assertNotEqual(fp1["source_sha256"], fp2["source_sha256"])

    def test_parallel_write_missing_lane_var_catches_c2_style_bug(self):
        import structural_validator as sv

        c2_bug = '''import torch
import tilelang
import tilelang.language as T
def build(m, n, *, block=256, threads=128):
    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            acc = T.alloc_fragment((4, 4), "float32")
            total = T.alloc_fragment((1,), "float32")
            for vt in T.serial(4):
                for lane, k in T.Parallel(threads, 4):
                    col = vt * threads * 4 + lane * 4 + k
                    if col < n:
                        acc[vt, k] += X[row, col]
            Y[row, 0] = total[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": "gfx936"})
'''
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, c2_bug, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("parallel_missing_loop_var" in e for e in errs), f"got errs={errs}")

    def test_2d_reduce_sum_to_1d_unit_buffer_catches_c1_style_bug(self):
        import structural_validator as sv

        c1_bug = '''import torch
import tilelang
import tilelang.language as T
def build(m, n, *, block=256, threads=128):
    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            acc = T.alloc_fragment((4, 4), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane, k in T.Parallel(4, 4):
                if lane < n:
                    acc[lane, k] += X[row, lane]
            T.reduce_sum(acc, total, dim=0)
            Y[row, 0] = total[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": "gfx936"})
'''
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, c1_bug, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("reduce_sum_shape_mismatch" in e for e in errs), f"got errs={errs}")

    def test_future_annotations_is_rejected_for_tilelang(self):
        import structural_validator as sv

        bad_future = "from __future__ import annotations\n" + PARENT_SOURCE.replace("block=256", "block=512")
        ok, errs, _ = sv.validate_week5_proposal(PARENT_SOURCE, bad_future, VALID_PROPOSAL, REGISTERED_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("future_annotations_forbidden" in e for e in errs), f"got errs={errs}")

    def test_audit_compiled_hip_detects_fake_vectorization_extra_allreduce_and_mmac(self):
        import structural_validator as sv

        fake_vec_hip = """
### R07
  *(float2*)(pa + 0) = make_float2(broadcast_var, broadcast_var);
  pa[0] = pa[0] + X[idx];
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], workspace_1);
  __syncthreads();
  rest[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(rest[0], workspace);
"""
        audit = sv.audit_compiled_hip(fake_vec_hip, claimed_mechanism="vectorized_load_aligned")
        self.assertEqual(audit["allreduce_count"], 2)
        self.assertEqual(audit["syncthreads_count"], 1)
        self.assertEqual(audit["global_vec_load_count"], 0)
        self.assertTrue(any("no_global_vector_load" in w for w in audit["claim_mismatches"]))
        self.assertTrue(any("multiple_allreduce" in w for w in audit["claim_mismatches"]))

        mmac_hip = "  __builtin_hcu_mmac_f32_16x16x16_f16(a, b, c);\n  __syncthreads();\n"
        mmac_audit = sv.audit_compiled_hip(mmac_hip, claimed_mechanism="mmac_pipeline")
        self.assertEqual(mmac_audit["mmac_call_count"], 1)
        self.assertEqual(mmac_audit["claim_mismatches"], [])


if __name__ == "__main__":
    unittest.main()
