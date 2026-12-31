"""Unit tests for silicon-verified gfx936 kernel templates, ISA enhancements, and floor override."""
from __future__ import annotations

import unittest

from optimization.hip_gfx936_library import (
    make_layernorm_hip,
    make_mmac_gemm_hip,
    make_mmac_gemm_v2_hip,
    make_reduce_sum_hip,
    make_softmax_hip,
)
from optimization.hip_isa_pmc import analyze_gfx936_assembly
from optimization.hip_live_runner import should_skip_regime
from optimization.hip_multishape import HIPRegimeVariant, partition_task_shapes
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes


class TestHipGfx936Library(unittest.TestCase):
    def test_packed_four_half_fragments_double_k_step_without_changing_launch(self):
        from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip
        from optimization.hip_geometry_routing import group_shapes
        from optimization.hip_safe_baseline import build_safe_portfolio
        from optimization.hip_v7_preflight import preflight_hip_variant_v7
        portfolio = build_safe_portfolio("matmul_v1")
        for db in (True, False):
            kw = dict(bm=64, bn=64, bk=32, wm=2, wn=2, kk_dbuf=db, fused_epilogue="plain",
                      pipeline="reg_double_buffer" if db else "reg_prefetch")
            old = make_mmac_gemm_kmaj_hip(**kw)
            trial = make_mmac_gemm_kmaj_hip(**kw, precision="f16_mmac")
            self.assertEqual(old.launch_spec, trial.launch_spec)
            self.assertEqual(old.knobs["static_lds_bytes"], trial.knobs["static_lds_bytes"])
            self.assertIn("KK_STEPS = BK / 16", trial.hip_source)
            self.assertIn("hlk_mmac_f32_16x16x16_f16", trial.hip_source)
            self.assertNotIn("hlk_mmac_f32_16x16x8_f32", trial.hip_source)
            self.assertIn("hlk_mmac_f32_16x16x8_f32", old.hip_source)
            for rid, members in group_shapes(portfolio).items():
                v = HIPRegimeVariant(rid, trial.hip_source, trial.launch_spec, trial.primitive_id, "C0", 1)
                self.assertTrue(preflight_hip_variant_v7(portfolio.abi, v, members).passed)

    def test_all_reduce_sum_regimes_pass_gate0_preflight(self) -> None:
        abi = build_task_abi_contract("reduce_sum_v1")
        shapes = task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        grouped = partition_task_shapes("reduce_sum_v1", shapes)
        for rid, rows in grouped.items():
            gk = make_reduce_sum_hip(
                symbol=f"rs_{rid}_hip",
                threads_per_row=64 if rid in ("decode_short", "tall_narrow") else 256,
                rows_per_block=2 if rid == "tall_narrow" else 1,
                vec_width=8,
                accum_mode="kahan_f32",
            )
            variant = HIPRegimeVariant(
                regime_id=rid,
                hip_source=gk.hip_source,
                launch_spec=gk.launch_spec,
                primitive_id=gk.primitive_id,
            )
            rep = preflight_hip_variant(abi, variant, rows)
            self.assertTrue(rep.passed, f"reduce_sum {rid} failed preflight: {rep.errors}")

    def test_all_layernorm_regimes_pass_gate0_preflight(self) -> None:
        abi = build_task_abi_contract("layernorm_compat_v1")
        shapes = task_shapes("layernorm_compat_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        grouped = partition_task_shapes("layernorm_compat_v1", shapes)
        for rid, rows in grouped.items():
            gk = make_layernorm_hip(
                symbol=f"ln_{rid}_hip",
                threads_per_row=64 if rid in ("decode_short", "tall_narrow") else 256,
                rows_per_block=2 if rid == "tall_narrow" else 1,
                vec_width=8,
                cache_mode="half_regs",
            )
            variant = HIPRegimeVariant(
                regime_id=rid,
                hip_source=gk.hip_source,
                launch_spec=gk.launch_spec,
                primitive_id=gk.primitive_id,
            )
            rep = preflight_hip_variant(abi, variant, rows)
            self.assertTrue(rep.passed, f"layernorm {rid} failed preflight: {rep.errors}")

    def test_all_matmul_and_fused_regimes_pass_gate0_preflight(self) -> None:
        for tk, epi in (("matmul_v1", "plain"), ("matmul_bias_silu_v1", "bias_silu_dual_round")):
            abi = build_task_abi_contract(tk)
            shapes = task_shapes(tk, spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
            grouped = partition_task_shapes(tk, shapes)
            for rid, rows in grouped.items():
                for prec, bm, bn, bk, wm, wn in (
                    ("f16_mmac", 64, 64, 32, 2, 2),
                    ("f32_mmac", 64, 64, 16, 2, 2),
                ):
                    gk = make_mmac_gemm_hip(
                        symbol=f"{tk}_{rid}_{prec}",
                        precision=prec,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        wm=wm,
                        wn=wn,
                        pad_a=8 if prec == "f16_mmac" else 4,
                        pad_b=8 if prec == "f16_mmac" else 4,
                        b_transposed=True,
                        double_buffer=(prec == "f16_mmac" and rid == "large_square"),
                        group_m=4,
                        fused_epilogue=epi,
                    )
                    variant = HIPRegimeVariant(
                        regime_id=rid,
                        hip_source=gk.hip_source,
                        launch_spec=gk.launch_spec,
                        primitive_id=gk.primitive_id,
                    )
                    rep = preflight_hip_variant(abi, variant, rows)
                    self.assertTrue(rep.passed, f"{tk} {rid} {prec} failed preflight: {rep.errors}")

    def test_mmac_rejects_mismatched_wave_tile_geometry(self) -> None:
        with self.assertRaises(ValueError):
            make_mmac_gemm_hip(bm=48, bn=64, bk=32, wm=2, wn=2)
        with self.assertRaises(ValueError):
            make_mmac_gemm_hip(bm=128, bn=128, bk=32, wm=2, wn=2, precision="f32_mmac", double_buffer=True)

    def test_isa_analyzer_counts_mmac_f32_and_scalarized_lds_read(self) -> None:
        asm = """
.amdhsa_next_free_vgpr 96
.amdhsa_next_free_sgpr 48
.amdhsa_private_segment_fixed_size 0
.amdhsa_group_segment_fixed_size 16384
v_mmac_16x16x8_f32 v[0:3], v[4:5], v[6:7], v[0:3]
v_mmac_f32_16x16x16_f16 v[8:11], v[12:13], v[14:15], v[8:11]
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
ds_read_u16 v20, v21
v_exp_f32 v22, v23
global_store_short v[24:25], v26, off
global_store_short v[24:25], v26, off
global_store_short v[24:25], v26, off
global_store_short v[24:25], v26, off
"""
        isa = analyze_gfx936_assembly(asm, block_threads=256, is_matmul=True)
        self.assertEqual(isa["v_mmac_f16_count"], 1)
        self.assertEqual(isa["v_mmac_f32_count"], 1)
        self.assertEqual(isa["v_mmac_count"], 2)
        self.assertEqual(isa["sfu_op_count"], 1)
        self.assertIn("SCALARIZED_LDS_READ", isa["isa_flags"])
        self.assertIn("UNVECTORIZED_GLOBAL_STORE", isa["isa_flags"])

    def test_measurement_aware_skip_regime(self) -> None:
        rows = [{"shape_id": "S02", "skip_default_search": True}]
        skip_no_m, _ = should_skip_regime(rows, None)
        self.assertTrue(skip_no_m)
        skip_slow_g0, reason = should_skip_regime(rows, {"S02": {"g0_median_us": 28.5}})
        self.assertFalse(skip_slow_g0)
        self.assertIn("g0_above_native_floor", reason)
        skip_fast_g0, _ = should_skip_regime(rows, {"S02": {"g0_median_us": 4.2}})
        self.assertTrue(skip_fast_g0)

    def test_softmax_template_passes_gate0(self) -> None:
        abi = build_task_abi_contract("softmax_v1")
        shapes = task_shapes("softmax_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        grouped = partition_task_shapes("softmax_v1", shapes)
        gk = make_softmax_hip(symbol="sm_decode_hip", threads_per_row=64, rows_per_block=1)
        variant = HIPRegimeVariant("decode_short", gk.hip_source, gk.launch_spec, gk.primitive_id)
        rep = preflight_hip_variant(abi, variant, grouped["decode_short"])
        self.assertTrue(rep.passed, rep.errors)

    def test_mmac_v2_all_layouts_and_pipelines_pass_gate0(self) -> None:
        for tk, epi in (("matmul_v1", "plain"), ("matmul_bias_silu_v1", "bias_silu_dual_round")):
            abi = build_task_abi_contract(tk)
            shapes = task_shapes(tk, spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
            grouped = partition_task_shapes(tk, shapes)
            configs = [
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "sync"),
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch"),
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "double_buffer"),
                ("f16_mmac", 64, 64, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch"),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "reg_prefetch"),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "double_buffer"),
                ("f16_mmac", 128, 128, 32, 4, 2, 4, 4, "transposed_vec4", "reg_prefetch"),
                ("f32_mmac", 64, 64, 16, 2, 2, 2, 2, "transposed_vec2", "sync"),
                ("f32_mmac", 64, 64, 16, 2, 2, 2, 2, "transposed_vec2", "reg_prefetch"),
                ("f32_mmac", 64, 64, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch"),
            ]
            for rid, rows in grouped.items():
                for cidx, (prec, bm, bn, bk, wm, wn, pa, pb, bl, pipe) in enumerate(configs):
                    gk = make_mmac_gemm_v2_hip(
                        symbol=f"mm2_{tk[:4]}_{rid[:6]}_c{cidx}",
                        precision=prec,
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        wm=wm,
                        wn=wn,
                        pad_a=pa,
                        pad_b=pb,
                        b_layout=bl,
                        pipeline=pipe,
                        group_m=4,
                        fused_epilogue=epi,
                    )
                    self.assertIn("va[TM]", gk.hip_source)
                    self.assertIn("vb[TN]", gk.hip_source)
                    self.assertIn("load_tile_unmasked_scalar", gk.hip_source)
                    if prec == "f32_mmac":
                        self.assertIn("reinterpret_cast<float2*>(&sA", gk.hip_source)
                    variant = HIPRegimeVariant(rid, gk.hip_source, gk.launch_spec, gk.primitive_id)
                    rep = preflight_hip_variant(abi, variant, rows)
                    self.assertTrue(rep.passed, f"{tk} v2 {rid} {prec} {bl} {pipe} failed: {rep.errors}")

    def test_mmac_v2_rejects_misaligned_and_mismatched_configs(self) -> None:
        with self.assertRaises(ValueError):
            make_mmac_gemm_v2_hip(precision="f16_mmac", b_layout="transposed_vec2")
        with self.assertRaises(ValueError):
            make_mmac_gemm_v2_hip(precision="f32_mmac", b_layout="transposed_vec4")
        with self.assertRaises(ValueError):
            make_mmac_gemm_v2_hip(precision="f16_mmac", b_layout="transposed_vec4", pad_b=2)
        with self.assertRaises(ValueError):
            make_mmac_gemm_v2_hip(precision="f16_mmac", b_layout="row_major", pad_b=4)

    def test_mmac_kmaj_half_lds_splitk_preflight_and_serialization(self) -> None:
        from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip
        from optimization.hip_multishape import HIPLaunchSpec, resolve_launch_calls

        for tk, epi, sk, exp_calls in (
            ("matmul_bias_silu_v1", "bias_silu_dual_round", 1, 1),
            ("matmul_bias_silu_v1", "bias_silu_dual_round", 3, 2),
            ("matmul_v1", "plain", 3, 2),
        ):
            abi = build_task_abi_contract(tk)
            rows = task_shapes(tk, spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
            gk = make_mmac_gemm_kmaj_hip(
                symbol=f"kmaj_{tk}_sk{sk}",
                bm=128,
                bn=128,
                bk=32,
                wm=2,
                wn=2,
                pipeline="reg_prefetch",
                kk_dbuf=True,
                group_m=8,
                split_k=sk,
                fused_epilogue=epi,
            )
            rt = HIPLaunchSpec.from_dict(gk.launch_spec.to_dict())
            self.assertEqual(rt, gk.launch_spec)
            resolved = rt.resolve_for_dims(abi.axes, [512, 4096, 4096], len(abi.args))
            calls = resolve_launch_calls(resolved, binary=0)
            self.assertEqual(len(calls), exp_calls)
            if sk > 1:
                self.assertEqual(calls[0]["grid"], [128, 3, 1])
                self.assertEqual(resolved["workspace"], [[[3, 512, 4096], "float32"]])
                self.assertEqual(calls[1]["grid"], [2048, 1, 1])
                self.assertIn("__half22float2", gk.hip_source)
                self.assertIn("hlk_mmac_f32_16x16x8_f32", gk.hip_source)
            variant = HIPRegimeVariant("wide_long_k", gk.hip_source, gk.launch_spec, gk.primitive_id)
            rep = preflight_hip_variant(abi, variant, rows)
            self.assertTrue(rep.passed, f"{tk} kmaj sk={sk} failed: {rep.errors}")
        with self.assertRaises(ValueError):
            make_mmac_gemm_kmaj_hip(bm=128, bn=128, bk=32, wm=2, wn=2, split_k=17)

    def test_f32_mmac_lds_f16_half_lds_unlocks_128x128_double_buffer(self) -> None:
        from optimization.hip_gfx936_library import instantiate_skeleton, make_mmac_gemm_v2_hip
        from optimization.hip_multishape import HIPRegimeVariant
        from optimization.hip_seed_extractor import build_task_abi_contract
        from optimization.hip_verifier import preflight_hip_variant
        from optimization.shape_registry import load_shape_spec, task_shapes

        abi = build_task_abi_contract("matmul_bias_silu_v1")
        grouped = partition_task_shapes(
            "matmul_bias_silu_v1",
            task_shapes("matmul_bias_silu_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json")),
        )
        gk = make_mmac_gemm_v2_hip(
            symbol="mmac_f32_lds_f16_test",
            precision="f32_mmac_lds_f16",
            bm=128,
            bn=128,
            bk=32,
            wm=4,
            wn=4,
            pad_a=4,
            pad_b=4,
            b_layout="transposed_vec4",
            pipeline="double_buffer",
            group_m=8,
            fused_epilogue="bias_silu_dual_round",
        )
        self.assertEqual(gk.knobs["static_lds_bytes"], 36864)
        self.assertIn("__shared__ _Float16 sA", gk.hip_source)
        self.assertIn("__half22float2", gk.hip_source)
        self.assertIn("hlk_mmac_f32_16x16x8_f32", gk.hip_source)
        self.assertIn("hlk_dual_round_bias_silu_f16", gk.hip_source)
        for rid, rows in grouped.items():
            rep = preflight_hip_variant(abi, HIPRegimeVariant(rid, gk.hip_source, gk.launch_spec, gk.primitive_id), rows)
            self.assertTrue(rep.passed, f"f32_mmac_lds_f16 preflight failed on {rid}: {rep.errors}")
        gk2 = instantiate_skeleton(
            "matmul_bias_silu_v1",
            "mmac_bias_def",
            {"precision": "f32_mmac_lds_f16", "bm": 128, "bn": 128, "pad_a": 4, "pad_b": 4, "b_layout": "transposed_vec4", "pipeline": "double_buffer"},
        )
        self.assertEqual(gk2.knobs["precision"], "f32_mmac_lds_f16")

    def test_v7_core_slots_extraction_tiers_and_guards(self) -> None:
        from optimization.hip_gfx936_library import (
            apply_slot_patch,
            describe_slots_for_source,
            extract_slots,
            make_add_relu_hip,
            make_layernorm_hip,
            make_mmac_gemm_v2_hip,
            make_reduce_sum_hip,
        )

        # 1. Core slot presence & tier classification across all 4 pilot families
        ar_slots = extract_slots(make_add_relu_hip(block_threads=256, vec_width=8, items_per_thread=2).hip_source)
        self.assertIn("ELEMENTWISE_MAIN_LOOP", ar_slots)
        self.assertNotIn("ADD_RELU_VEC4", ar_slots)
        self.assertEqual(ar_slots["ELEMENTWISE_MAIN_LOOP"]["tier"], "core")
        self.assertEqual(ar_slots["ELEMENTWISE_MAIN_LOOP"]["max_chars"], 8192)

        rs_slots = extract_slots(make_reduce_sum_hip(threads_per_row=64, rows_per_block=4, vec_width=8, accum_mode="fp32").hip_source)
        self.assertIn("REDUCE_MAIN_LOOP", rs_slots)
        self.assertNotIn("REDUCE_VEC8_ACCUM", rs_slots)
        self.assertEqual(rs_slots["REDUCE_MAIN_LOOP"]["tier"], "core")

        for cm in ("half_regs", "two_pass"):
            ln_slots = extract_slots(make_layernorm_hip(threads_per_row=64, rows_per_block=1, vec_width=8, cache_mode=cm).hip_source)
            self.assertIn("LAYERNORM_STATS_REDUCE", ln_slots)
            self.assertIn("LAYERNORM_AFFINE", ln_slots)
            self.assertEqual(ln_slots["LAYERNORM_STATS_REDUCE"]["tier"], "core")
            self.assertEqual(ln_slots["LAYERNORM_AFFINE"]["tier"], "epilogue")

        for pipe in ("reg_prefetch", "double_buffer"):
            mm_src = make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline=pipe).hip_source
            mm_slots = extract_slots(mm_src)
            self.assertIn("GEMM_K_LOOP_SCHEDULE", mm_slots)
            self.assertIn("GEMM_EPILOGUE", mm_slots)
            self.assertEqual(mm_slots["GEMM_K_LOOP_SCHEDULE"]["tier"], "core")
            self.assertEqual(mm_slots["GEMM_EPILOGUE"]["tier"], "epilogue")

        sync_slots = extract_slots(make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline="sync").hip_source)
        self.assertNotIn("GEMM_K_LOOP_SCHEDULE", sync_slots)
        self.assertIn("GEMM_EPILOGUE", sync_slots)

        # 2. Static guards: #define/#include rejection, unbalanced braces, comment-brace tolerance, per-tier char caps
        mm_src = make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline="double_buffer").hip_source
        with self.assertRaisesRegex(ValueError, "preprocessor|#define"):
            apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "#define HIP_DIM_K 16\ncompute_tile(0);")
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "for (int kt = 0; kt < num_k_tiles; ++kt) { compute_tile(0);")
        # Review Focus #1: braces inside comments or string literals must NOT break balance check
        comment_ok = apply_slot_patch(
            mm_src,
            "GEMM_K_LOOP_SCHEDULE",
            "// note: ignore unmatched } in comment\n/* and { in block comment */\nfor (int kt = 0; kt < num_k_tiles; ++kt) {\n    compute_tile(kt & 1);\n}\n",
        )
        self.assertIn("compute_tile(kt & 1);", comment_ok)
        # String literal braces must also be ignored cleanly
        str_ok = apply_slot_patch(
            mm_src,
            "GEMM_K_LOOP_SCHEDULE",
            'const char* _tag = "{{}";\n(void)_tag;\nfor (int kt = 0; kt < num_k_tiles; ++kt) {\n    compute_tile(kt & 1);\n}\n',
        )
        self.assertIn("compute_tile(kt & 1);", str_ok)
        with self.assertRaisesRegex(ValueError, "4096"):
            apply_slot_patch(mm_src, "GEMM_EPILOGUE", "return hlk_f32_to_f16_rn(acc_val); // " + "x" * 4100)
        ok_5k = apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "// " + ("a" * 5000) + "\ncompute_tile(0);")
        self.assertIn("compute_tile(0);", ok_5k)
        with self.assertRaisesRegex(ValueError, "8192"):
            apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "// " + ("a" * 8200) + "\ncompute_tile(0);")

        # 3. describe_slots_for_source filtering & metadata
        desc_core_only = describe_slots_for_source(mm_src, allowed_slot_ids={"GEMM_K_LOOP_SCHEDULE"})
        self.assertEqual([d["slot_id"] for d in desc_core_only], ["GEMM_K_LOOP_SCHEDULE"])
        self.assertEqual(desc_core_only[0]["tier"], "core")

    def test_v7_gate0_exempts_launch_bounds_but_rejects_real_dim_hardcode(self) -> None:
        from optimization.hip_gfx936_library import make_reduce_sum_hip
        from optimization.hip_multishape import HIPRegimeVariant
        from optimization.hip_seed_extractor import build_task_abi_contract
        from optimization.hip_v7_preflight import preflight_hip_variant_v7
        from optimization.shape_registry import load_shape_spec, task_shapes

        abi = build_task_abi_contract("reduce_sum_v1")
        all_shapes = task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))

        # 1. Valid 512-thread and 1024-thread skeletons must PASS Gate 0 even when M=512 / N=1024 exist in the regime
        for tpr, rpb in ((64, 8), (512, 1), (1024, 1)):
            kern = make_reduce_sum_hip(
                symbol=f"rs_t{tpr}_r{rpb}",
                threads_per_row=tpr,
                rows_per_block=rpb,
                vec_width=8,
                accum_mode="fp32",
            )
            var = HIPRegimeVariant("all_shapes", kern.hip_source, kern.launch_spec, kern.primitive_id)
            rep = preflight_hip_variant_v7(abi, var, all_shapes)
            self.assertTrue(rep.passed, f"Expected pass for TPR={tpr}, RPB={rpb}, got {rep.errors}")

        # 2. Review Focus #2: real tensor-dimension hardcode in loop body alongside __launch_bounds__(512) MUST STILL FAIL
        bad_kern = make_reduce_sum_hip(symbol="rs_bad_hardcode", threads_per_row=512, rows_per_block=1, vec_width=8, accum_mode="fp32")
        bad_src = bad_kern.hip_source.replace("if (row >= HIP_DIM_M)", "if (row >= 512 || row >= HIP_DIM_M)", 1)
        bad_var = HIPRegimeVariant("all_shapes", bad_src, bad_kern.launch_spec, bad_kern.primitive_id)
        bad_rep = preflight_hip_variant_v7(abi, bad_var, all_shapes)
        self.assertFalse(bad_rep.passed)
        self.assertTrue(any(e["code"] == "SINGLE_SHAPE_HARDCODED_DIMENSION" for e in bad_rep.errors))

    def test_v7_remaining_five_ops_core_slots_and_tiers(self) -> None:
        from optimization.hip_gfx936_library import (
            apply_slot_patch,
            extract_slots,
            make_residual_rmsnorm_hip,
            make_rmsnorm_hip,
            make_silu_hip,
            make_softmax_hip,
            make_swiglu_hip,
        )

        cases = [
            ("silu", make_silu_hip(block_threads=256, vec_width=8, items_per_thread=2).hip_source, "SILU_MAIN_LOOP", "SILU_MATH"),
            ("swiglu", make_swiglu_hip(block_threads=256, vec_width=8, items_per_thread=2).hip_source, "SWIGLU_MAIN_LOOP", "SWIGLU_MATH"),
            ("rmsnorm_hr", make_rmsnorm_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="half_regs").hip_source, "RMSNORM_STATS_REDUCE", "RMSNORM_SCALE"),
            ("rmsnorm_2p", make_rmsnorm_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="two_pass").hip_source, "RMSNORM_STATS_REDUCE", "RMSNORM_SCALE"),
            ("res_rms_hr", make_residual_rmsnorm_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="half_regs").hip_source, "RES_RMSNORM_STATS_REDUCE", "RES_RMSNORM_SCALE"),
            ("res_rms_2p", make_residual_rmsnorm_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="two_pass").hip_source, "RES_RMSNORM_STATS_REDUCE", "RES_RMSNORM_SCALE"),
            ("softmax_hr", make_softmax_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="half_regs").hip_source, "SOFTMAX_MAIN_LOOP", "SOFTMAX_EXP"),
            ("softmax_2p", make_softmax_hip(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="two_pass").hip_source, "SOFTMAX_MAIN_LOOP", "SOFTMAX_EXP"),
        ]
        for label, src, core_sid, epi_sid in cases:
            slots = extract_slots(src)
            self.assertIn(core_sid, slots, f"{label} missing {core_sid}")
            self.assertIn(epi_sid, slots, f"{label} missing {epi_sid}")
            self.assertEqual(slots[core_sid]["tier"], "core", label)
            self.assertEqual(slots[epi_sid]["tier"], "epilogue", label)
            self.assertEqual(slots[core_sid]["max_chars"], 8192, label)
            self.assertEqual(slots[epi_sid]["max_chars"], 4096, label)
            patched = apply_slot_patch(src, core_sid, slots[core_sid]["body"] + "\n// v7 smoke")
            self.assertIn("// v7 smoke", patched)


if __name__ == "__main__":
    unittest.main()
