"""Exercise default-free selection, explicit errors and model-visible parameters."""
import json
import unittest

from agent.hip_skeleton_agent import build_coder_payload, build_debugger_payload, build_judge_payload
from optimization.hip_gfx936_library import SKELETON_CATALOG, describe_skeleton_for_task, instantiate_skeleton


def explicit_scalar_options(description):
    domains = description["allowed_knobs"]
    knobs = {key: sorted(options)[0] for key, options in domains.items()}
    if "precision" in knobs:
        knobs.update(b_layout="row_major", pad_a=8, pad_b=8, pipeline="sync")
    if "edge_mode" in knobs:
        knobs["edge_mode"] = "standard"
    if "wave_count" in knobs:
        knobs["local_compensation"] = True
    return knobs


class CapabilityCatalogTest(unittest.TestCase):
    def test_all_tasks_admit_an_explicit_fallback_and_check_limits(self):
        for task in SKELETON_CATALOG:
            with self.subTest(task=task):
                desc = describe_skeleton_for_task(task, catalog_seed=18)
                self.assertNotIn("defaults", desc)
                self.assertNotIn("L04", json.dumps(desc))
                knobs = explicit_scalar_options(desc)
                fallback = instantiate_skeleton(task, "scalar_fallback", knobs, catalog_seed=18)
                self.assertGreater(fallback.launch_spec.block[0], 0)
                if "wave_count" in knobs:
                    limit = {**knobs, "rows_per_block": 8}
                    invalid = {**limit, "wave_count": 2}
                elif "threads_per_row" in knobs:
                    limit = {**knobs, "threads_per_row": 1024}
                    invalid = {**limit, "rows_per_block": 2}
                elif "block_threads" in knobs:
                    limit = {**knobs, "block_threads": 1024}
                    invalid = {**limit, "block_threads": 1023}
                else:
                    limit = {**knobs, "bm": 64, "bn": 64, "wm": 4, "wn": 4}
                    invalid = {**limit, "bm": 32}
                instantiate_skeleton(task, "legal_boundary", limit, catalog_seed=18)
                with self.assertRaises(ValueError):
                    instantiate_skeleton(task, "illegal_boundary", invalid, catalog_seed=18)
                with self.assertRaisesRegex(ValueError, "explicit writable"):
                    instantiate_skeleton(task, "omitted", {}, catalog_seed=18)

    def test_capability_seed_alters_order_only(self):
        a = describe_skeleton_for_task("reduce_sum_v1", catalog_seed=7)
        b = describe_skeleton_for_task("reduce_sum_v1", catalog_seed=8)
        self.assertNotEqual(list(a["allowed_knobs"]), list(b["allowed_knobs"]))
        self.assertEqual({k: set(v) for k,v in a["allowed_knobs"].items()},
                         {k: set(v) for k,v in b["allowed_knobs"].items()})
        self.assertEqual(a, describe_skeleton_for_task("reduce_sum_v1", catalog_seed=7))
        self.assertIn("threads_per_row", describe_skeleton_for_task("reduce_sum_v1")["allowed_knobs"])

    def test_read_only_metadata_is_not_prompted_as_parameters(self):
        task = "matmul_bias_silu_v1"
        readonly = dict(fused_epilogue="hidden", static_lds_bytes=1, version="trace", unaligned_vec2=True)
        params = dict(bm=64, **readonly)
        common = dict(task_key=task, catalog_seed=7)
        judge = build_judge_payload(**common, arm="wall_only", round_idx=1, max_rounds=1,
                    grouped_shapes={"all": [{"shape_id": "S", "values": [5, 9, 13]}]},
                    regime_state={"all": {"current_knobs": params, "tried_knobs": [params]}},
                    history=[{"knobs": params}])
        coder = build_coder_payload(**common, regime_id="all", shapes=[], judge_decision={}, parent_knobs=params)
        debugger = build_debugger_payload(**common, regime_id="all", shapes=[], failed_stage="compile",
                                           failure_diagnostic="", failing_action="instantiate_skeleton",
                                           failing_knobs=params, failing_hip_source="")
        for obj in (judge, coder, debugger):
            for k in readonly:
                self.assertNotIn(k, json.dumps(obj))

    def test_matmul_clamped_outer_tail_is_neutral_and_validated(self):
        desc = describe_skeleton_for_task("matmul_v1", catalog_seed=19)
        self.assertIn("edge_mode", desc["allowed_knobs"])
        self.assertEqual(set(desc["allowed_knobs"]["edge_mode"]), {"standard", "clamped_outer_tail"})
        self.assertNotIn("edge_mode", describe_skeleton_for_task("matmul_v1")["allowed_knobs"])
        base = explicit_scalar_options(desc)
        k32 = instantiate_skeleton(
            "matmul_v1", "edge32_test",
            {**base, "edge_mode": "clamped_outer_tail", "precision": "f16_mmac", "bm": 32, "bn": 32, "bk": 32, "wm": 2, "wn": 2},
            catalog_seed=19,
        )
        self.assertEqual(k32.launch_spec.block, (256, 1, 1))
        self.assertIn("HIP_DIM_M", k32.hip_source)
        self.assertNotIn("M04", k32.hip_source)
        k64 = instantiate_skeleton(
            "matmul_v1", "edge64_test",
            {**base, "edge_mode": "clamped_outer_tail", "precision": "f16_mmac", "bm": 64, "bn": 64, "bk": 16, "wm": 2, "wn": 2},
            catalog_seed=19,
        )
        self.assertEqual(k64.launch_spec.block, (256, 1, 1))
        with self.assertRaisesRegex(ValueError, "clamped_outer_tail"):
            instantiate_skeleton(
                "matmul_v1", "bad_edge",
                {**base, "edge_mode": "clamped_outer_tail", "precision": "f16_mmac", "bm": 128, "bn": 128, "bk": 32, "wm": 2, "wn": 2},
                catalog_seed=19,
            )

    def test_preflight_exempts_shared_max_block_capacity_but_rejects_hardcoded_dim(self):
        from optimization.hip_v7_preflight import _strip_launch_and_thread_constants

        ok_src = "__shared__ float s_sum[1024];\nfor (int i = threadIdx.x; i < HIP_DIM_N; i += blockDim.x) {}"
        bad_src = "__shared__ float s_sum[1024];\nfor (int i = 0; i < 1024; ++i) {}"
        dim_src = "__shared__ float row_cache[4096];"
        self.assertNotIn("1024", _strip_launch_and_thread_constants(ok_src))
        self.assertIn("1024", _strip_launch_and_thread_constants(bad_src))
        self.assertIn("4096", _strip_launch_and_thread_constants(dim_src))
