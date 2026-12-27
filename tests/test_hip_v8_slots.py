from __future__ import annotations

import unittest


class TestHipV8SlotHelpers(unittest.TestCase):
    def test_abi_header_contains_safe_nontemporal_helpers(self) -> None:
        from optimization.hip_multishape import HIP_SHAPE_ABI_HEADER

        self.assertIn("hlk_nt_load_u4", HIP_SHAPE_ABI_HEADER)
        self.assertIn("hlk_nt_store_u4", HIP_SHAPE_ABI_HEADER)
        self.assertIn("reinterpret_cast<const unsigned int*>(ptr)", HIP_SHAPE_ABI_HEADER)

    def test_slot_docs_do_not_recommend_raw_uint4_nontemporal_calls(self) -> None:
        from optimization.hip_gfx936_library import _SLOT_METADATA

        for slot_id in ("ELEMENTWISE_MAIN_LOOP", "SILU_MAIN_LOOP", "SWIGLU_MAIN_LOOP"):
            description = str(_SLOT_METADATA[slot_id]["description"])
            self.assertNotIn("__builtin_nontemporal_load`/`store", description)
            self.assertIn("hlk_nt_load_u4", description)
            self.assertIn("hlk_nt_store_u4", description)

    def test_all_core_slots_have_structured_local_contracts(self) -> None:
        from optimization.hip_gfx936_library import _SLOT_METADATA

        core = {sid: meta for sid, meta in _SLOT_METADATA.items() if meta.get("tier") == "core"}
        self.assertEqual(
            set(core),
            {
                "ELEMENTWISE_MAIN_LOOP", "SILU_MAIN_LOOP", "SWIGLU_MAIN_LOOP",
                "REDUCE_MAIN_LOOP", "LAYERNORM_STATS_REDUCE", "RMSNORM_STATS_REDUCE",
                "RES_RMSNORM_STATS_REDUCE", "SOFTMAX_MAIN_LOOP", "GEMM_K_LOOP_SCHEDULE",
            },
        )
        for meta in core.values():
            self.assertTrue(meta.get("visible_locals"))
            self.assertTrue(meta.get("allowed_helpers"))

    def test_extract_and_describe_slots_emit_contract_fields(self) -> None:
        from optimization.hip_gfx936_library import describe_slots_for_source, extract_slots, make_add_relu_hip

        source = make_add_relu_hip(vec_width=8, block_threads=256, items_per_thread=1).hip_source
        slots = extract_slots(source)
        self.assertIn("ELEMENTWISE_MAIN_LOOP", slots)
        self.assertIn("visible_locals", slots["ELEMENTWISE_MAIN_LOOP"])
        self.assertIn("allowed_helpers", slots["ELEMENTWISE_MAIN_LOOP"])
        described = describe_slots_for_source(source)
        row = next(item for item in described if item["slot_id"] == "ELEMENTWISE_MAIN_LOOP")
        self.assertTrue(row["visible_locals"])
        self.assertTrue(row["allowed_helpers"])
