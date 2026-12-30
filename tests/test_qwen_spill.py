import unittest

from scripts.run_qwen_spill import REMAPS, SPLITS, remap, resources_ok


class SpillTests(unittest.TestCase):
    def test_reject_partial_or_spilling_isa(self):
        record = dict(v_mmac_f32_count=16, vgpr_count=73, scratch_spill_bytes=0, vgpr_spill_count=0)
        self.assertTrue(resources_ok(record))
        for key in record:
            self.assertFalse(resources_ok({k: v for k, v in record.items() if k != key}))
        for key in ("scratch_spill_bytes", "vgpr_spill_count"):
            self.assertFalse(resources_ok({**record, key: 1}))
        self.assertFalse(resources_ok(None))

    def test_remap_keeps_rounding(self):
        for name in REMAPS:
            v = remap(name, SPLITS[0]["child_regime"])
            self.assertIn("hlk_dual_round_bias_silu_f16", v.hip_source)
            self.assertIn("hlk_mmac_f32_16x16x8_f32", v.hip_source)
            self.assertEqual(v.launch_spec.block, (512, 1, 1))
