import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from optimization.hip_profile import normalize_profile, load_profile


class HipProfileNormalizedTests(unittest.TestCase):
    def test_loading_normalized_profile_preserves_static_mmac_and_launch(self):
        candidate = "a" * 64
        shape = "L04"
        profile = normalize_profile(
            {
                "grid": [256, 32, 1], "block": [128, 1, 1], "lds_bytes": 0,
                "vgpr_per_thread": 31, "sgpr_per_wave": 24,
                "static_mmac_instructions": 0,
                "kernel_median_us": 3911.8, "complete_call_median_us": 3955.7,
            },
            candidate_id=candidate, shape_id=shape,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            loaded = load_profile(path, candidate_id=candidate, shape_id=shape)
        self.assertEqual(loaded["static"]["static_mmac_instructions"], 0)
        self.assertEqual(loaded["static"]["grid"], [256, 32, 1])
        self.assertEqual(loaded["timing"]["complete_call_median_us"], 3955.7)


if __name__ == "__main__":
    unittest.main()
