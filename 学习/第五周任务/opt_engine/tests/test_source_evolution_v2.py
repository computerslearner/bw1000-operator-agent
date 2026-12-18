import json
import sys
import tempfile
import unittest
from pathlib import Path

WEEK5_DIR = Path(__file__).resolve().parents[2]
if str(WEEK5_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK5_DIR))

from opt_engine.algo_patterns import retrieve_algo_patterns
from opt_engine.evolution_archive import EvolutionArchive
from opt_engine.hip_sandbox import (
    apply_hip_patch,
    extract_compact_hipcc_errors,
    validate_freeform_hip_source,
)
from opt_engine.hip_source_agent import _compute_step_token_budget
from opt_engine.roofline_router import analyze_roofline_headroom


class SourceEvolutionV2Tests(unittest.TestCase):
    def test_roofline_router_flags_algo_rewrite_for_s2_and_2048_and_ceiling_for_reducesum(self):
        r_s2 = analyze_roofline_headroom(
            operator_kind="matmul",
            dims=(64, 1024, 512),
            current_us=30.5,
            library_us=7.8,
            grid_blocks=8,
        )
        self.assertEqual(r_s2["route_mode"], "ALGO_REWRITE_REQUIRED")
        self.assertIn("split_k_gemm", r_s2["recommended_pattern_tags"])
        self.assertGreater(r_s2["gap_to_library"], 3.0)

        r_2048 = analyze_roofline_headroom(
            operator_kind="matmul",
            dims=(2048, 2048, 2048),
            current_us=133.4,
            library_us=58.5,
            grid_blocks=128,
            lds_bank_conflict_pct=13.69,
            isa_flags=["NARROW_16B_LDS_WRITES: 64/69"],
        )
        self.assertEqual(r_2048["route_mode"], "ALGO_REWRITE_REQUIRED")
        self.assertIn("lds_xor_swizzle_write_read", r_2048["recommended_pattern_tags"])
        self.assertIn("warp_shuffle_epilogue", r_2048["recommended_pattern_tags"])

        r_red = analyze_roofline_headroom(
            operator_kind="reduce_sum",
            dims=(4096, 4096),
            current_us=50.7,
            library_us=59.8,
        )
        self.assertEqual(r_red["route_mode"], "NEAR_PHYSICAL_CEILING")

    def test_algo_patterns_retrieval_is_compact_and_targeted(self):
        res = retrieve_algo_patterns(tags=["split_k_gemm", "warp_shuffle_epilogue"], operator_kind="matmul", max_cards=2)
        self.assertEqual(res["returned_tags"], ["split_k_gemm", "warp_shuffle_epilogue"])
        self.assertLess(len(json.dumps(res, ensure_ascii=False)), 4096)

    def test_freeform_hip_validator_accepts_seed_kernels_and_blocks_cheats(self):
        seed_dir = WEEK5_DIR / "opt_engine" / "seed_kernels"
        for fname in ("mmac_s2_base.hip", "mmac_2048_base.hip"):
            src = (seed_dir / fname).read_text(encoding="utf-8")
            ok, errs = validate_freeform_hip_source(src, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
            self.assertTrue(ok, f"{fname} failed validation: {errs}")

        cheat_src = '#include <rocblas/rocblas.h>\n__global__ void k(){}\nvoid hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C){ C.copy_(torch::mm(A, B)); }\n'
        ok, errs = validate_freeform_hip_source(cheat_src, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
        self.assertFalse(ok)
        self.assertTrue(any("vendor_blas" in e for e in errs))
        self.assertTrue(any("torch_library" in e for e in errs))

    def test_patch_and_compact_compiler_error_extraction(self):
        base = "int a = 1;\nint b = 2;\nint c = a + b;\n"
        ok, patched, err = apply_hip_patch(base, [{"target": "int b = 2;", "replacement": "int b = 4;"}])
        self.assertTrue(ok, err)
        self.assertIn("int b = 4;", patched)

        diag = extract_compact_hipcc_errors("cuda.hip:2:5: error: unknown type name 'foo'\n", base)
        self.assertEqual(len(diag["errors"]), 1)
        self.assertEqual(diag["errors"][0]["line"], 2)

    def test_evolution_archive_tracks_generations_champion_and_falsified(self):
        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "archive.json"
            arc = EvolutionArchive(arch_p)
            arc.register_node(
                node_id="N0", parent_id=None, hip_path="n0.hip",
                wall_us=30.0, achieved_tflops=2.2, speedup_vs_base=1.0,
                algorithm_family="base", summary="base",
            )
            arc.register_node(
                node_id="N1", parent_id="N0", hip_path="n1.hip",
                wall_us=11.5, achieved_tflops=5.8, speedup_vs_base=2.61,
                algorithm_family="split_k", summary="splitk=8",
            )
            arc.record_falsified(
                attempt_id="N2", parent_id="N1", algorithm_family="atomic_half",
                hypothesis="try half atomic", outcome="compile_failed",
            )
            arc2 = EvolutionArchive(arch_p)
            self.assertEqual(arc2.champion_id, "N1")
            self.assertEqual(arc2.nodes["N1"]["generation"], 1)
            digest = arc2.get_compact_digest()
            self.assertEqual(digest["champion_id"], "N1")
            self.assertEqual(len(digest["recent_falsified"]), 1)
            self.assertLess(len(json.dumps(digest, ensure_ascii=False)), 1024)

    def test_dtk2504_hip_api_guard_and_adaptive_token_budget(self):
        bad_ldcg = (
            "__global__ void k(float* p){ float x = __ldcg(p); *p = x; }\n"
            "void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C){ __builtin_amdgcn_mmac_f32_16x16x16f16(a,b,c); }\n"
        )
        ok, errs = validate_freeform_hip_source(bad_ldcg, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
        self.assertFalse(ok)
        self.assertTrue(any("dtk2504_no_ldcg" in e for e in errs))

        bad_shfl_vec = (
            "__global__ void k(){ auto y = __shfl_xor(acc[i][j], 16, 64); }\n"
            "void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C){ __builtin_amdgcn_mmac_f32_16x16x16f16(a,b,c); }\n"
        )
        ok, errs = validate_freeform_hip_source(bad_shfl_vec, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
        self.assertFalse(ok)
        self.assertTrue(any("dtk2504_shfl_scalar_only" in e for e in errs))

        good_shfl_scalar = (
            "__global__ void k(){ float y = __shfl_xor(acc[i][j][lane_g ^ 1], 16, 64); }\n"
            "void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C){ __builtin_amdgcn_mmac_f32_16x16x16f16(a,b,c); }\n"
        )
        ok, errs = validate_freeform_hip_source(good_shfl_scalar, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
        self.assertTrue(ok, f"scalar __shfl_xor should be allowed: {errs}")

        m1, t1 = _compute_step_token_budget({"max_tokens": 12288, "thinking_token_budget": 3072}, step=2)
        m2, t2 = _compute_step_token_budget({"max_tokens": 12288, "thinking_token_budget": 3072}, step=5)
        self.assertEqual((m1, t1), (8192, 1024))
        self.assertEqual((m2, t2), (4096, 512))

        cards = retrieve_algo_patterns(tags=["warp_shuffle_epilogue"], operator_kind="matmul", max_cards=1)
        self.assertIn("out[lane_g ^ 3] = __shfl_xor(acc[lane_g ^ 3], 48, 64)", cards["cards"][0]["core_idea"])

    def test_v3_isa_occupancy_vec4_ratio_and_waitcnt_interleave(self) -> None:
        from opt_engine.isa_analyzer import analyze_gfx936_assembly

        # 512T with 124 VGPR & 25600B LDS -> 1 blk/CU, 64b > 128b loads, lgkmcnt staircase
        asm = """
        .amdhsa_next_free_vgpr 124
        .amdhsa_next_free_sgpr 24
        .amdhsa_group_segment_fixed_size 25600
        .amdhsa_private_segment_fixed_size 0
        global_load_dwordx4 v[0:3], v[4:5], off
        global_load_dwordx2 v[6:7], v[8:9], off
        global_load_dwordx2 v[10:11], v[8:9], off
        global_load_dwordx2 v[12:13], v[8:9], off
        """ + "\n".join(
            [
                "s_waitcnt lgkmcnt(3)\nv_mmac_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]"
                for _ in range(4)
            ]
            + [
                "v_mmac_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]"
                for _ in range(12)
            ]
        )
        res = analyze_gfx936_assembly(asm, operator_kind="matmul", block_threads=512)
        self.assertEqual(res["occupancy"]["blocks_per_cu"], 1)
        self.assertEqual(res["occupancy"]["waves_per_simd_vgpr"], 2)
        self.assertEqual(res["global_load"]["vec4_128b_ratio"], 0.25)
        self.assertGreaterEqual(res["mmac_interleave"]["lgkm_waits_near_mmac"], 4)
        joined_flags = " | ".join(res["isa_flags"])
        self.assertIn("LOW_CU_RESIDENCY_1_BLK", joined_flags)
        self.assertIn("SUBOPTIMAL_64B_GLOBAL_LOAD", joined_flags)
        self.assertIn("SERIALIZED_WAITCNT_STAIRCASE", joined_flags)

        # 256T with 128 VGPR & 16384B LDS -> 2 blk/CU!
        res2 = analyze_gfx936_assembly(
            ".amdhsa_next_free_vgpr 128\n.amdhsa_group_segment_fixed_size 16384\n",
            operator_kind="matmul",
            block_threads=256,
        )
        self.assertEqual(res2["occupancy"]["blocks_per_cu"], 2)

    def test_v3_hip_primitives_header_and_h2_unified_source(self) -> None:
        from opt_engine.hip_direct_backend import compose_hip_mmac_h2_module_source, generate_hip_mmac_h2_source

        h2_src = generate_hip_mmac_h2_source()
        ok, errs = validate_freeform_hip_source(h2_src, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
        self.assertTrue(ok, f"H2 source rejected: {errs}")
        for sym in (
            "b_swizzle_0bc",
            "a_phys_bk32_0bc",
            "a_phys_bk64_0bc",
            "warp_shuffle_store_c_fp16",
            "warp_shuffle_store_w_fp32",
            "hip_mmac_h2_128x128x32_regpf_kernel",
            "hip_mmac_h2_64x64x64_kernel",
            "hip_mmac_h2_splitk_stage1_kernel",
            "splitk_reduce_vec4_kernel",
            "hip_mmac_h2_generic_tail_kernel",
        ):
            self.assertIn(sym, h2_src)
        mod_py = compose_hip_mmac_h2_module_source()
        compile(mod_py, "h2_candidate.py", "exec")

        cards = retrieve_algo_patterns(tags=["hip_primitives_header"], operator_kind="matmul", max_cards=1)
        self.assertEqual(cards["returned_tags"], ["hip_primitives_header"])
        self.assertIn("hip_primitives.cuh", cards["cards"][0]["core_idea"])


if __name__ == "__main__":
    unittest.main()
