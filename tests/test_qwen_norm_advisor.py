import hashlib
import math
import unittest

from agent.qwen_norm_advisor import make_payload, request_coverage


class QwenNormAdvisorTests(unittest.TestCase):
    def test_request_coverage_is_conservative_serial_estimate(self):
        value = request_coverage(10.0, 84, 90000.0)
        self.assertTrue(math.isclose(value["serial_share"], 840.0 / 90000.0))
        self.assertFalse(value["scope_can_reach_gate_estimate"])

    def test_request_coverage_rejects_invalid_measurements(self):
        with self.assertRaises(ValueError):
            request_coverage(0.0, 84, 90000.0)
        with self.assertRaises(ValueError):
            request_coverage(10.0, 0, 90000.0)

    def test_short_row_action_space_keeps_fusion(self):
        parent = b"parent"
        profile = {
            "shape": [1, 3584],
            "source": hashlib.sha256(parent).hexdigest(),
            "pci": "0000:bf:00.0",
            "visible": {
                "full_call_us": 10.0,
                "inv_stream_span_us": 3.0,
                "apply_stream_span_us": 6.0,
                "launches": 2,
                "inv_block": 256,
            },
        }
        payload = make_payload(profile, parent, "fragment")
        self.assertEqual(set(payload["choices"]), {"keep", "fuse"})


if __name__ == "__main__":
    unittest.main()
