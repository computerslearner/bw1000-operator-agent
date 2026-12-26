import hashlib
import tempfile
import unittest
from pathlib import Path

from optimization.hip_candidates import HIPCandidateStore
from optimization.hip_campaign import FeedbackCampaign, same_card_timing_gate
from optimization.hip_profile import normalize_profile, profile_digest
from optimization.hip_transforms import validate_hip_patch


SOURCE = '''// HIP_AGENT_LOCKED_BEGIN
extern "C" __global__ void fused_kernel(const __half* a, __half* out) {
// HIP_AGENT_LOCKED_END
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __half2float(a[i]);
  out[i] = __float2half_rn(x);
}
'''

PATCH = b'''diff --git a/kernel.hip b/kernel.hip
--- a/kernel.hip
+++ b/kernel.hip
@@ -3,5 +3,7 @@
 // HIP_AGENT_LOCKED_END
   int i = blockIdx.x * blockDim.x + threadIdx.x;
   float x = __half2float(a[i]);
+  float prefetched = x;
+  x = prefetched;
   out[i] = __float2half_rn(x);
 }
'''


class HIPFeedbackTests(unittest.TestCase):
    def test_g0_lineage_and_feedback_patch_are_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = HIPCandidateStore(Path(tmp) / "store")
            digest = hashlib.sha256(b"contract").hexdigest()
            g0 = store.register_g0(task_key="matmul_bias_silu_v1", task_hash=digest,
                                   tilelang_source_sha256=hashlib.sha256(b"tilelang").hexdigest(),
                                   hip_source=SOURCE, provenance={"arch": "gfx936", "pci": "0000:bf:00.0"})
            campaign = FeedbackCampaign(store)
            response = {
                "action": "patch", "mechanism_family": "memory_pipeline", "evidence_ids": ["p0"],
                "hypothesis": "reuse the loaded value before writeback", "expected_observation": "fewer redundant loads",
                "falsification": "ISA and complete-call time do not change", "patch": PATCH.decode(),
                "affected_shapes": ["L04"], "unchanged_shapes": ["L03"], "risk_shapes": ["M04"],
                "fallback": "retain G0",
            }
            attempt = campaign.apply_response(g0.id, response, allowed_families=["memory_pipeline"])
            self.assertIsNotNone(attempt.candidate_id)
            candidate = store.load(attempt.candidate_id)
            self.assertEqual(candidate.manifest["g0_tilelang_source_sha256"], g0.manifest["g0_tilelang_source_sha256"])
            self.assertEqual(candidate.manifest["parent_id"], g0.id)

    def test_locked_abi_is_rejected(self):
        changed = SOURCE.replace("const __half* a", "__half* a") + "// prefetch\n"
        report = validate_hip_patch(SOURCE, changed, transform_family="memory_pipeline")
        self.assertFalse(report.passed)
        self.assertTrue(any(item["code"] == "ABI_SIGNATURE_CHANGED" for item in report.errors))

    def test_hcu_vector_load_is_registered_memory_mechanism(self):
        changed = SOURCE.replace(
            "  float x = __half2float(a[i]);\n",
            "  for (int k = 0; k < 4; k += 4) {\n"
            "    auto packed = tl::hcu_buffer_load<half_t, 4, false>(a, i + k);\n"
            "    (void)packed;\n"
            "  }\n"
            "  float x = __half2float(a[i]);\n",
        )
        report = validate_hip_patch(SOURCE, changed, transform_family="memory_pipeline")
        self.assertTrue(report.passed, report.errors)

    def test_profile_keeps_missing_dynamic_fields_unknown(self):
        profile = normalize_profile({"block": [64, 1, 1], "timing": {"complete_call_median_us": 10.0}},
                                    candidate_id="c" * 64, shape_id="L04")
        self.assertEqual(profile["dynamic"]["occupancy"], "unknown")
        self.assertEqual(profile["static"]["threads"], 64)
        self.assertEqual(len(profile_digest(profile)), 64)

    def test_same_card_gate_uses_three_times_aa_drift(self):
        gate = same_card_timing_gate(
            aa_reference_us=[100, 100], aa_repeat_us=[102, 102], parent_us=[100, 100],
            candidate_us=[93, 93, 93], controls={}, correctness_passed=True, structural_changed=True)
        self.assertTrue(gate.passed)
        self.assertAlmostEqual(gate.useful_gain_threshold, 0.06)


if __name__ == "__main__":
    unittest.main()

