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
