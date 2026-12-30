"""Unit tests for P3 structured feedback and repeated-error escalation."""
import unittest

from optimization.hip_feedback import (
    build_repeated_error_escalation,
    build_structured_resource_feedback,
    extract_error_signature,
)


class StructuredFeedbackTests(unittest.TestCase):
    def test_detects_repeated_numeric_error_without_shape_labels(self):
        sig1 = extract_error_signature("gate2_correctness", "L04/uniform-s2027: bad=1 max_err=1.52588e-05 (tol atol=1e-05)")
        sig2 = extract_error_signature("gate2_correctness", "T03/uniform-s999: bad=1 max_err=1.9e-05 (tol atol=1e-05)")
        self.assertNotIn("L04", str(sig1))
        self.assertEqual(sig1["kind"], sig2["kind"])
        self.assertIsNone(build_repeated_error_escalation([sig1], sig1))
        esc = build_repeated_error_escalation([sig1, sig2], sig2)
        self.assertIsNotNone(esc)
        self.assertEqual(esc["repeat_count"], 2)
        self.assertEqual(esc["recommended_direction"], "escalate_reduction_or_rounding_stage")
        self.assertIn("cross-wave", esc["guidance"])
        self.assertIn("sizeof", esc["guidance"])

    def test_distinct_error_does_not_escalate(self):
        s1 = extract_error_signature("gate2_correctness", "bad=1 max_err=1.5e-05")
        s2 = extract_error_signature("gate1_compile", "error: redefinition of typedef float4")
        self.assertIsNone(build_repeated_error_escalation([s1, s2], s2))
        s3 = extract_error_signature("gate1_compile", "error: redefinition of float4")
        esc = build_repeated_error_escalation([s2, s3], s3)
        self.assertIsNotNone(esc)
        self.assertEqual(esc["recommended_direction"], "fix_compile_interface_mismatch")

    def test_missing_resources_and_zero_lds_are_explicitly_distinguished(self):
        res = build_structured_resource_feedback(
            {"vgpr_count": 18, "sgpr_count": 16, "lds_bytes": 0, "vgpr_spill_count": 0, "scratch_spill_bytes": 0},
            pmc=None,
        )
        self.assertEqual(res["resources"]["lds_bytes"], 0)
        self.assertNotIn("lds_bytes", res["missing_fields"])
        self.assertIn("pmc_counters", res["missing_fields"])
        self.assertIsNone(res["observed_pmc"])
        res_null = build_structured_resource_feedback({"vgpr_count": 18, "lds_bytes": None}, pmc=None)
        self.assertIsNone(res_null["resources"]["lds_bytes"])
        self.assertIn("lds_bytes", res_null["missing_fields"])


if __name__ == "__main__":
    unittest.main()
