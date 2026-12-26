import hashlib
import tempfile
import unittest
from pathlib import Path

from agent.hip_shape_feedback import ShapeAwareFeedbackController
from optimization.hip_candidates import HIPCandidateStore
from optimization.hip_profile import normalize_profile
from agent.model_backends import ModelReply


SOURCE = '''// HIP_AGENT_LOCKED_BEGIN
extern "C" __global__ void reduce_kernel(const __half* a, float* out) {
// HIP_AGENT_LOCKED_END
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __half2float(a[i]);
  out[i] = x;
}
'''

PATCH = '''diff --git a/kernel.hip b/kernel.hip
--- a/kernel.hip
+++ b/kernel.hip
@@ -3,5 +3,7 @@
 // HIP_AGENT_LOCKED_END
   int i = blockIdx.x * blockDim.x + threadIdx.x;
+  auto packed = tl::hcu_buffer_load<half_t, 4, false>(a, i);
+  (void)packed;
   float x = __half2float(a[i]);
   out[i] = x;
 }
'''


class HipShapeFeedbackControllerTests(unittest.TestCase):
    def _setup(self, root: str):
        store = HIPCandidateStore(Path(root) / "store")
        task_hash = hashlib.sha256(b"reduce-contract").hexdigest()
        tile_hash = hashlib.sha256(b"frozen-tilelang").hexdigest()
        parent = store.register_g0(
            task_key="reduce_sum_v1",
            task_hash=task_hash,
            tilelang_source_sha256=tile_hash,
            hip_source=SOURCE,
            provenance={},
            shape_id="A",
            shape_values=[128, 8192],
            shape_role="fallback",
        )
        profile = normalize_profile(
            {"timing": {"kernel_median_us": 10.0, "complete_call_median_us": 11.0}},
            candidate_id=parent.id,
            shape_id="A",
        )
        shape = {
            "task_key": "reduce_sum_v1",
            "shape_id": "A",
            "values": [128, 8192],
            "dtype": "float32",
            "layout": "row_major",
            "stage": "prefill",
        }
        contract = {"task_key": "reduce_sum_v1", "task_hash": task_hash}
        controller = ShapeAwareFeedbackController(store)
        request = controller.build_request(
            mode="code",
            parent_id=parent.id,
            shape=shape,
            profile=profile,
            hardware_card={"arch": "gfx936", "wavefront_size": 64, "compute_units": 80},
            task_contract=contract,
            shape_board=[{
                "shape_id": "A", "regime_id": "aligned_vector_reduction",
                "candidate_id": parent.id, "status": "baseline",
            }],
        )
        return controller, request, parent, contract

    def test_request_contains_source_and_locked_candidate_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, request, parent, _ = self._setup(tmp)
            self.assertEqual(request.route.selected_skill, "reduce_sum_vectorization")
            self.assertEqual(request.context["parent"]["source"], SOURCE)
            self.assertEqual(request.context["candidate_gate"]["shape_id"], "A")
            self.assertEqual(request.context["candidate_gate"]["required_scope"], "shape_specific")

    def test_diagnosis_and_strategy_are_tied_to_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller, request, _, _ = self._setup(tmp)
            card = request.route.metric_card
            diagnosis = {
                "target_shape": "A",
                "regime": request.shape.regime_id,
                "bottleneck_hypothesis": "aligned loads can use a wider vector interior",
                "confidence": "geometric_prediction",
                "selected_axis": request.route.selected_axis,
                "selected_skill": request.route.selected_skill,
                "evidence_ids": list(request.route.evidence_ids),
                "unknown_fields": list(card.unknown_fields),
            }
            self.assertEqual(controller.validate_diagnosis(request, diagnosis)["target_shape"], "A")
            bad = dict(diagnosis, selected_skill="reduce_sum_split_reduction")
            with self.assertRaises(ValueError):
                controller.validate_diagnosis(request, bad)
            strategy = {
                "target_shapes": ["A"],
                "candidate_scope": "shape_specific",
                "mechanism": "vectorized reduction interior",
                "selected_axis": request.route.selected_axis,
                "source_regions": ["load loop"],
                "expected_changes": ["wider aligned loads"],
                "falsification": ["static load ISA unchanged"],
                "fallback": "retain G0",
            }
            self.assertEqual(controller.validate_strategy(request, strategy)["candidate_scope"], "shape_specific")
            with self.assertRaises(ValueError):
                controller.validate_strategy(request, dict(strategy, candidate_scope="global"))

    def test_patch_is_normalized_and_shape_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller, request, parent, _ = self._setup(tmp)
            response = {
                "action": "patch",
                "mechanism_family": "memory_pipeline",
                "evidence_ids": list(request.route.evidence_ids),
                "hypothesis": "reuse the aligned load value",
                "expected_observation": "the aligned load path changes",
                "falsification": "no load instruction change",
                "patch": "```diff\n" + PATCH + "```",
                "affected_shapes": ["A"],
                "unchanged_shapes": [],
                "risk_shapes": [],
                "fallback": "retain G0",
            }
            attempt = controller.apply_feedback_response(request, parent_id=parent.id, response=response)
            self.assertIsNotNone(attempt.candidate_id)
            candidate = controller.store.load(attempt.candidate_id)
            self.assertEqual(candidate.shape_id, "A")
            scope = candidate.manifest["provenance"]["shape_scope"]
            self.assertEqual(scope["role"], "candidate")
            self.assertIn("patch_normalization", candidate.manifest["provenance"])

    def test_parent_from_another_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = HIPCandidateStore(Path(tmp) / "store")
            task_hash = hashlib.sha256(b"reduce-contract").hexdigest()
            parent = store.register_g0(
                task_key="reduce_sum_v1", task_hash=task_hash,
                tilelang_source_sha256=hashlib.sha256(b"tile").hexdigest(),
                hip_source=SOURCE, provenance={}, shape_id="B", shape_values=[16, 16384],
                shape_role="fallback",
            )
            profile = normalize_profile({}, candidate_id=parent.id, shape_id="B")
            controller = ShapeAwareFeedbackController(store)
            with self.assertRaises(ValueError):
                controller.build_request(
                    mode="diagnosis", parent_id=parent.id,
                    shape={"shape_id": "A", "values": [128, 8192], "dtype": "float32",
                           "layout": "row_major", "stage": "prefill"},
                    profile=profile,
                    hardware_card={"arch": "gfx936"},
                    task_contract={"task_key": "reduce_sum_v1", "task_hash": task_hash},
                )

    def test_missing_evidence_context_cannot_emit_a_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = HIPCandidateStore(Path(tmp) / "store")
            task_hash = hashlib.sha256(b"reduce-short-contract").hexdigest()
            parent = store.register_g0(
                task_key="reduce_sum_v1", task_hash=task_hash,
                tilelang_source_sha256=hashlib.sha256(b"tile-short").hexdigest(),
                hip_source=SOURCE, provenance={}, shape_id="S", shape_values=[8, 128],
                shape_role="fallback",
            )
            profile = normalize_profile({}, candidate_id=parent.id, shape_id="S")
            request = ShapeAwareFeedbackController(store).build_request(
                mode="diagnosis", parent_id=parent.id,
                shape={"shape_id": "S", "values": [8, 128], "dtype": "float32",
                       "layout": "row_major", "stage": "decode"},
                profile=profile, hardware_card={"arch": "gfx936"},
                task_contract={"task_key": "reduce_sum_v1", "task_hash": task_hash},
            )
            self.assertEqual(request.allowed_family, "measurement_required")
            self.assertIsNone(request.context["candidate_gate"]["allowed_transform_family"])

    def test_model_transport_receives_only_the_bound_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller, request, _, _ = self._setup(tmp)

            class FakeBackend:
                def request(self, config, system, payload, schema):
                    self.payload = payload
                    return b"request"

                def dispatch(self, config, body, timeout):
                    return b"reply"

                def decode(self, config, raw):
                    return ModelReply('{"ok": true}', {"total_tokens": 3}, "stop", "fake")

            backend = FakeBackend()
            value, usage = controller.invoke_model(
                request, model_config={"name": "fake"}, system_prompt="one shape", schema=None,
                backend=backend,
            )
            self.assertEqual(value, {"ok": True})
            self.assertEqual(usage["total_tokens"], 3)
            self.assertEqual(backend.payload["shape"]["shape_id"], "A")
            self.assertEqual(backend.payload["parent"]["source"], SOURCE)


if __name__ == "__main__":
    unittest.main()
