from __future__ import annotations

import unittest


class TestHipV8MatmulTrackB(unittest.TestCase):
    def test_default_catalog_is_v7_and_rejects_kmaj_precision(self) -> None:
        from optimization.hip_gfx936_library import SKELETON_CATALOG, describe_skeleton_for_task, instantiate_skeleton

        for task in ("matmul_v1", "matmul_bias_silu_v1"):
            described = describe_skeleton_for_task(task)
            self.assertEqual(described["allowed_knobs"], SKELETON_CATALOG[task]["allowed_knobs"])
            self.assertNotIn("kmaj_f32_mmac", described["allowed_knobs"]["precision"])
            with self.assertRaises(ValueError):
                instantiate_skeleton(task, "default_track", {"precision": "kmaj_f32_mmac"})

    def test_extended_catalog_materializes_single_kernel_kmaj(self) -> None:
        from optimization.hip_gfx936_library import describe_skeleton_for_task, instantiate_skeleton

        knobs = {
            "precision": "kmaj_f32_mmac",
            "bm": 64,
            "bn": 64,
            "bk": 32,
            "wm": 2,
            "wn": 2,
            "pipeline": "reg_prefetch",
            "group_m": 8,
        }
        described = describe_skeleton_for_task("matmul_v1", extended_catalog=True)
        self.assertIn("kmaj_f32_mmac", described["allowed_knobs"]["precision"])
        generated = instantiate_skeleton("matmul_v1", "track_b", knobs, extended_catalog=True)
        self.assertEqual(generated.knobs["split_k"], 1)
        self.assertEqual(generated.launch_spec.workspace, ())
        self.assertIn("// @SLOT:GEMM_K_LOOP_SCHEDULE", generated.hip_source)
        self.assertIn("// @END_SLOT:GEMM_K_LOOP_SCHEDULE", generated.hip_source)

    def test_extended_catalog_materializes_matmul_kmaj_f16_split_k5(self) -> None:
        from optimization.hip_gfx936_library import describe_skeleton_for_task, instantiate_skeleton

        described = describe_skeleton_for_task("matmul_v1", extended_catalog=True)
        self.assertIn("kmaj_f16_mmac", described["allowed_knobs"]["precision"])
        generated = instantiate_skeleton(
            "matmul_v1",
            "track_b_f16",
            {
                "precision": "kmaj_f16_mmac",
                "bm": 128,
                "bn": 128,
                "bk": 32,
                "wm": 2,
                "wn": 2,
                "pipeline": "reg_prefetch",
                "group_m": 8,
                "split_k": 5,
            },
            extended_catalog=True,
        )
        self.assertEqual(generated.knobs["precision"], "kmaj_f16_mmac")
        self.assertEqual(generated.knobs["split_k"], 5)
        self.assertEqual(generated.launch_spec.workspace, (((5, "HIP_DIM_M", "HIP_DIM_N"), "float32"),))
        self.assertEqual(len(generated.launch_spec.extra_calls), 1)
        self.assertIn("hlk_mmac_f32_16x16x16_f16", generated.hip_source)
        self.assertIn("__half2* out2", generated.hip_source)
        self.assertIn("uint2", generated.hip_source)

    def test_matmul_bias_does_not_expose_kmaj_f16(self) -> None:
        from optimization.hip_gfx936_library import describe_skeleton_for_task

        described = describe_skeleton_for_task("matmul_bias_silu_v1", extended_catalog=True)
        self.assertNotIn("kmaj_f16_mmac", described["allowed_knobs"]["precision"])

    def test_payload_and_materialization_record_track(self) -> None:
        from agent.hip_skeleton_agent import build_coder_payload, build_debugger_payload, build_judge_payload

        rows = [{"shape_id": "M01", "values": [64, 64, 32]}]
        state = {"r0": {"shape_timings": {}, "promoted_count": 0, "consecutive_failures": 0, "tried_knobs": []}}
        judge = build_judge_payload(
            arm="full_isa_pmc",
            task_key="matmul_v1",
            round_idx=0,
            max_rounds=6,
            grouped_shapes={"r0": rows},
            regime_state=state,
            history=[],
            enable_extended_catalog=True,
        )
        self.assertEqual(judge["catalog_track"], "B_extended")
        self.assertTrue(judge["enable_extended_catalog"])
        coder = build_coder_payload(
            task_key="matmul_v1",
            regime_id="r0",
            shapes=rows,
            judge_decision={},
            parent_knobs=None,
            enable_extended_catalog=True,
        )
        self.assertEqual(coder["catalog_track"], "B_extended")
        self.assertIn("kmaj_f32_mmac", coder["skeleton"]["allowed_knobs"]["precision"])
        debugger = build_debugger_payload(
            task_key="matmul_v1",
            regime_id="r0",
            shapes=rows,
            failed_stage="gate1_compile",
            failure_diagnostic="synthetic",
            failing_action="instantiate_skeleton",
            failing_knobs={},
            failing_hip_source="",
            enable_extended_catalog=True,
        )
        self.assertEqual(debugger["catalog_track"], "B_extended")


if __name__ == "__main__":
    unittest.main()
