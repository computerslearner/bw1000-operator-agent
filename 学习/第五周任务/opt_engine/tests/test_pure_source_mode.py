"""Unit tests for Week 5 pure-TileLang source optimization mode (`--session-mode pure_source`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

WEEK5_ROOT = Path(__file__).resolve().parents[2]
REDUCE_HARNESS = WEEK5_ROOT / "ReduceSum结构优化" / "harness_v5"
MMAC_HARNESS = WEEK5_ROOT / "MMAC矩阵乘优化" / "harness_mmac"
for p in (str(WEEK5_ROOT), str(REDUCE_HARNESS), str(MMAC_HARNESS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from opt_engine.pure_source_helpers import (
    apply_source_patches,
    build_per_shape_health_card,
    check_pure_tilelang_boundary,
    extract_tilelang_hip_source,
    validate_pure_source_causal_chain,
)
import structural_validator as sv
import week5_reducesum_runner as r_runner
import week5_mmac_runner as m_runner


VALID_PURE_TL_REDUCE = '''import torch
import tilelang
import tilelang.language as T

def build(m, n, *, block=256, threads=128):
    rows_per_block = 4 if (m >= 512 and n <= 512) else 1
    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(T.ceildiv(m, rows_per_block), threads=threads) as bx:
            partial = T.alloc_fragment((rows_per_block, block), "float32")
            total = T.alloc_fragment((rows_per_block,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n, block)):
                for r, lane in T.Parallel(rows_per_block, block):
                    row = bx * rows_per_block + r
                    col = tile * block + lane
                    if row < m and col < n:
                        partial[r, lane] += X[row, col]
            T.reduce_sum(partial, total, dim=1)
            for r in T.Parallel(rows_per_block):
                row = bx * rows_per_block + r
                if row < m:
                    Y[row, 0] = total[r]
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
'''


class PureSourceModeTests(unittest.TestCase):
    def test_pure_tilelang_boundary_rejects_inline_hip_and_accepts_tilelang(self):
        self.assertEqual(check_pure_tilelang_boundary(VALID_PURE_TL_REDUCE), [])

        inline_hip = '''import torch
from torch.utils.cpp_extension import load_inline
HIP = "__global__ void k() {}"
def build(m, n):
    return load_inline(name="k", cpp_sources="", cuda_sources=HIP)
'''
        errs = check_pure_tilelang_boundary(inline_hip)
        self.assertTrue(any("pure_tilelang_violation" in e for e in errs))
        self.assertTrue(any("pure_tilelang_required" in e for e in errs))

    def test_apply_source_patches_success_and_error_cases(self):
        base = "a = 1\nb = 2\nc = 3\n"
        ok, patched, errs = apply_source_patches(base, [
            {"target": "b = 2", "replacement": "b = 20"},
            {"target": "c = 3", "replacement": "c = 30"},
        ])
        self.assertTrue(ok, errs)
        self.assertEqual(patched, "a = 1\nb = 20\nc = 30\n")

        ok2, patched2, errs2 = apply_source_patches(base, [{"target": "missing", "replacement": "x"}])
        self.assertFalse(ok2)
        self.assertEqual(patched2, base)
        self.assertTrue(any("not found" in e for e in errs2))

        ok3, _, errs3 = apply_source_patches("x = 1\nx = 1\n", [{"target": "x = 1", "replacement": "x = 2"}])
        self.assertFalse(ok3)
        self.assertTrue(any("matched 2 times" in e for e in errs3))

    def test_extract_tilelang_hip_source_from_multistage_closure(self):
        class _FakeKernel:
            def __init__(self, src: str):
                self._src = src

            def get_kernel_source(self) -> str:
                return self._src

        k1 = _FakeKernel("extern \"C\" __global__ void stage1() { __builtin_hcu_mmac_f32_16x16x16_f16(); }")
        k2 = _FakeKernel("extern \"C\" __global__ void stage2() {}")

        def run(a, b, c):
            return k1, k2

        extracted = extract_tilelang_hip_source(run)
        self.assertIn("stage1", extracted)
        self.assertIn("stage2", extracted)
        audit = sv.audit_compiled_hip(extracted, claimed_mechanism="mmac_split_k")
        self.assertGreaterEqual(audit["mmac_call_count"], 1)

    def test_health_card_ablation_arms_and_no_hip_direct_leakage(self):
        pmc = {
            "grid_blocks": 8192,
            "workgroup_size": 128,
            "kernel_us": 45.0,
            "vgpr": 24,
            "sgpr": 16,
            "lds_bytes": 512,
            "scratch_bytes": 0,
            "alu_pct": 12.0,
            "lds_bank_conflict_pct": 0.0,
            "l1_stall_pct": 2.0,
            "l2_hit_pct": 55.0,
            "l2_read_amplification": 1.0,
        }
        arm_a = build_per_shape_health_card(
            operator_kind="reduce_sum",
            shape_id="M4_tall",
            dims={"m": 8192, "n": 128},
            parent_wall_us=52.0,
            pytorch_wall_us=18.0,
            pmc_kernel=pmc,
            ablation_arm="wall_only",
        )
        self.assertNotIn("bottleneck_diagnosis", arm_a)
        self.assertNotIn("resources_and_residency", arm_a)

        arm_c = build_per_shape_health_card(
            operator_kind="reduce_sum",
            shape_id="M4_tall",
            dims={"m": 8192, "n": 128},
            parent_wall_us=52.0,
            pytorch_wall_us=18.0,
            pmc_kernel=pmc,
            hip_audit={"global_vec_load_count": 0, "allreduce_count": 1, "syncthreads_count": 1},
            ablation_arm="hw_profile_skill",
        )
        self.assertEqual(arm_c["bottleneck_diagnosis"]["primary_bottleneck"], "TINY_BLOCK_SCHEDULING_OVERHEAD")
        joined_rx = " ".join(arm_c["bottleneck_diagnosis"]["prescriptions"])
        self.assertNotIn("HIP-Direct", joined_rx)

    def test_pure_source_tool_schemas_remove_shortcuts_and_respect_ablation_arms(self):
        for builder, expected_submit in (
            (r_runner._get_pure_source_tool_schemas, "submit_structural_candidate"),
            (m_runner._get_pure_source_tool_schemas, "submit_mmac_candidate"),
        ):
            arm_c_names = {t["function"]["name"] for t in builder("hw_profile_skill")}
            self.assertIn(expected_submit, arm_c_names)
            self.assertIn("patch_candidate_source", arm_c_names)
            self.assertIn("profile_candidate", arm_c_names)
            self.assertNotIn("micro_sweep_reduce", arm_c_names)
            self.assertNotIn("compose_and_verify_reduce", arm_c_names)
            self.assertNotIn("micro_sweep_mmac", arm_c_names)
            self.assertNotIn("compose_and_verify_dispatch", arm_c_names)

            arm_a_names = {t["function"]["name"] for t in builder("wall_only")}
            self.assertNotIn("profile_candidate", arm_a_names)
            self.assertNotIn("estimate_reduce_config", arm_a_names)
            self.assertNotIn("estimate_mmac_config", arm_a_names)
            self.assertIn("patch_candidate_source", arm_a_names)

    def test_pure_source_validator_accepts_multi_row_tilelang_and_requires_causal_chain(self):
        parent = (WEEK5_ROOT.parents[1] / "kernels" / "hcu" / "reduce_sum_fp32.py").read_text(encoding="utf-8")
        prop = {
            "parent_evidence_ids": ["parent_profile_M4_tall"],
            "bottleneck_hypothesis": "M4_tall launches 8192 tiny blocks (102.4 blk/CU) with only 128 elements per block.",
            "selected_skill_strategy": "ReduceSum Strategy 1: Multi-Row per Block (4 rows/block) with 2D T.Parallel and dim=1 reduce_sum.",
            "expected_metric_change": "grid_blocks drops 4x (8192->2048), cutting block launch overhead and improving wall_us.",
            "falsification": "Revert if wall_us fails to beat parent across 3 windows or scratch > 0.",
            "mechanism_family": "multi_row_block",
        }
        ok, errs, _ = sv.validate_week5_proposal(
            parent, VALID_PURE_TL_REDUCE, prop, {"parent_profile_M4_tall"}, pure_tilelang=True
        )
        self.assertTrue(ok, errs)
        self.assertEqual(validate_pure_source_causal_chain(prop, ablation_arm="hw_profile_skill"), [])


if __name__ == "__main__":
    unittest.main()
