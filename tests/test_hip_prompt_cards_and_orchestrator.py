import hashlib
import tempfile
import unittest
from pathlib import Path

from agent.hip_prompt_cards import get_prompt_card, regime_guidance, render_system_prompt
from agent.hip_shape_feedback import ShapeAwareFeedbackController
from agent.hip_shape_orchestrator import ShapeAgentOrchestrator
from agent.model_backends import ModelReply
from optimization.hip_candidates import HIPCandidateStore
from optimization.hip_profile import normalize_profile


SOURCE = '''// HIP_AGENT_LOCKED_BEGIN
extern "C" __global__ void reduce_kernel(const __half* a, float* out) {
// HIP_AGENT_LOCKED_END
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __half2float(a[i]);
  out[i] = x;
}
'''


class PromptCardsTests(unittest.TestCase):
    def test_cards_are_short_and_mode_specific(self):
        card = get_prompt_card("diagnosis", "reduce_sum_vectorization")
        self.assertIn("bottleneck_hypothesis", card.required_output)
        self.assertIn("unknown", " ".join(card.rules))
        self.assertNotEqual(get_prompt_card("diagnosis").card_id, get_prompt_card("code").card_id)

    def test_regime_guidance_is_shape_conditioned(self):
        self.assertIn("启动", regime_guidance({"task_key": "matmul_v1", "regime_id": "small_decode"}, {}))
        self.assertIn("partial", regime_guidance({"task_key": "reduce_sum_v1", "regime_id": "long_reduction_low_rows"}, {"selected_skill": "reduce_sum_split_reduction"}))
        prompt = render_system_prompt(
            mode="diagnosis", skill_id="reduce_sum_vectorization",
            hardware_card={"arch": "gfx936", "wavefront_size": 64},
            shape={"task_key": "reduce_sum_v1", "regime_id": "aligned_vector_reduction"},
            route={"selected_skill": "reduce_sum_vectorization"},
        )
        self.assertIn("只返回 JSON", prompt)
        self.assertIn("向量化", prompt)


class OrchestratorTests(unittest.TestCase):
    def _request(self, root):
        store = HIPCandidateStore(Path(root) / "store")
        task_hash = hashlib.sha256(b"contract").hexdigest()
        parent = store.register_g0(
            task_key="reduce_sum_v1", task_hash=task_hash,
            tilelang_source_sha256=hashlib.sha256(b"tile").hexdigest(),
            hip_source=SOURCE, provenance={}, shape_id="A", shape_values=[128, 8192], shape_role="fallback",
        )
        profile = normalize_profile({}, candidate_id=parent.id, shape_id="A")
        controller = ShapeAwareFeedbackController(store)
        request = controller.build_request(
            mode="diagnosis", parent_id=parent.id,
            shape={"shape_id": "A", "values": [128, 8192], "dtype": "float32", "layout": "row_major", "stage": "prefill"},
            profile=profile, hardware_card={"arch": "gfx936", "wavefront_size": 64},
            task_contract={"task_key": "reduce_sum_v1", "task_hash": task_hash},
        )
        return controller, request

    def test_orchestrator_validates_and_records_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller, request = self._request(tmp)

            class FakeBackend:
                def request(self, config, system, payload, schema):
                    self.system = system
                    return b"request"

                def dispatch(self, config, body, timeout):
                    return b"reply"

                def decode(self, config, raw):
                    payload = {
                        "target_shape": "A", "regime": "aligned_vector_reduction",
                        "bottleneck_hypothesis": "aligned interior loads",
                        "confidence": "geometric_prediction",
                        "selected_axis": "memory_pipeline",
                        "selected_skill": "reduce_sum_vectorization",
                        "evidence_ids": ["profile.kernel_median_us", "profile.complete_call_median_us"],
                        "unknown_fields": ["occupancy", "dram_bytes", "dram_bandwidth_bytes_per_second", "mmac_utilization", "lds_bank_conflicts", "stall_reason"],
                    }
                    return ModelReply(__import__("json").dumps(payload), {"total_tokens": 5}, "stop", "fake")

            orch = ShapeAgentOrchestrator(controller, request)
            with self.assertRaises(ValueError):
                orch.request_mode(mode="plan", model_config={"name": "fake"}, backend=FakeBackend())
            value, usage = orch.request_mode(mode="diagnosis", model_config={"name": "fake"}, backend=FakeBackend())
            self.assertEqual(value["target_shape"], "A")
            self.assertEqual(usage["total_tokens"], 5)
            self.assertEqual(orch.receipt_bundle()["receipts"][0]["mode"], "diagnosis")


if __name__ == "__main__":
    unittest.main()
