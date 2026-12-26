import hashlib
import tempfile
import unittest
from pathlib import Path

from optimization.hip_candidates import HIPCandidateStore
from optimization.hip_patch_normalizer import normalize_feedback_patch
from optimization.hip_portfolio import HIPShapePortfolio, load_portfolio


SOURCE = '''extern "C" __global__ void fused_kernel(const __half* a, __half* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __half2float(a[i]);
  out[i] = __float2half_rn(x);
}
'''


class HipPortfolioAndPatchTests(unittest.TestCase):
    def setUp(self):
        self.task_hash = hashlib.sha256(b"contract").hexdigest()
        self.tile_hash = hashlib.sha256(b"tilelang").hexdigest()

    def _store(self, root):
        return HIPCandidateStore(Path(root) / "store")

    def test_normalizer_preserves_raw_hash_and_repairs_hunk_counts(self):
        raw = "```diff\n" + (
            "diff --git a/kernel.hip b/kernel.hip\n"
            "--- a/kernel.hip\n+++ b/kernel.hip\n"
            "@@ -1,1 +1,1 @@\n"
            " extern \"C\" __global__ void fused_kernel(const __half* a, __half* out) {\n"
            "+  // memory pipeline probe\n"
            " }\n"
        ) + "```"
        normalized = normalize_feedback_patch(raw)
        self.assertEqual(normalized.raw_sha256, hashlib.sha256(raw.encode()).hexdigest())
        self.assertNotEqual(normalized.raw_sha256, normalized.normalized_sha256)
        self.assertIn("markdown_fence_removed", normalized.reasons)
        self.assertIn("unified_hunk_counts_recomputed", normalized.reasons)
        self.assertIn("@@ -1,2 +1,3 @@", normalized.patch)

    def test_portfolio_routes_each_shape_and_rejects_cross_shape_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            l04 = store.register_g0(
                task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                tilelang_source_sha256=self.tile_hash, hip_source=SOURCE,
                provenance={"shape_scope": {"shape_id": "L04", "shape_values": [4096, 512, 4096],
                                             "role": "fallback", "source_is_shape_specialized": True}},
                shape_id="L04", shape_values=[4096, 512, 4096], shape_role="fallback")
            l03 = store.register_g0(
                task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                tilelang_source_sha256=self.tile_hash, hip_source=SOURCE + "// L03\n",
                provenance={}, shape_id="L03", shape_values=[512, 4096, 4096], shape_role="control")
            portfolio = HIPShapePortfolio.create(
                store=store, task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                hardware_snapshot_sha256="a" * 64,
                bindings={
                    "L04": {"candidate_id": l04.id, "role": "candidate"},
                    "L03": {"candidate_id": l03.id, "role": "control"},
                }, required_shapes=["L04", "L03"])
            path = portfolio.save(Path(tmp) / "portfolio.json")
            loaded = load_portfolio(path, store=store)
            self.assertEqual(loaded.route("L04", store).id, l04.id)
            self.assertEqual(loaded.route("L03", store).id, l03.id)
            self.assertFalse(loaded.formal_performance_eligible)

            with self.assertRaises(ValueError):
                HIPShapePortfolio.create(
                    store=store, task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                    hardware_snapshot_sha256="a" * 64,
                    bindings={"L04": {"candidate_id": l04.id, "role": "candidate"},
                              "L03": {"candidate_id": l04.id, "role": "control"}},
                    required_shapes=["L04", "L03"])

    def test_legacy_g0_is_allowed_only_as_explicit_frozen_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            legacy = store.register_g0(
                task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                tilelang_source_sha256=self.tile_hash, hip_source=SOURCE, provenance={})
            portfolio = HIPShapePortfolio.create(
                store=store, task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                hardware_snapshot_sha256="b" * 64,
                bindings={"L03": {"candidate_id": legacy.id, "role": "fallback", "legacy_frozen": True}},
                required_shapes=["L03"])
            self.assertEqual(portfolio.route("L03", store).id, legacy.id)
            with self.assertRaises(ValueError):
                HIPShapePortfolio.create(
                    store=store, task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                    hardware_snapshot_sha256="b" * 64,
                    bindings={"L03": {"candidate_id": legacy.id, "role": "candidate"}},
                    required_shapes=["L03"])

    def test_shape_scoped_patch_promotes_role_from_fallback_to_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            parent = store.register_g0(
                task_key="matmul_bias_silu_v1", task_hash=self.task_hash,
                tilelang_source_sha256=self.tile_hash, hip_source=SOURCE,
                provenance={}, shape_id="L04", shape_values=[4096, 512, 4096], shape_role="fallback")
            patch = (
                b"diff --git a/kernel.hip b/kernel.hip\n"
                b"--- a/kernel.hip\n+++ b/kernel.hip\n"
                b"@@ -1,4 +1,5 @@\n"
                b" extern \"C\" __global__ void fused_kernel(const __half* a, __half* out) {\n"
                b"   int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                b"+  // memory pipeline probe\n"
                b"   float x = __half2float(a[i]);\n"
                b"   out[i] = __float2half_rn(x);\n"
                b" }\n"
            )
            candidate = store.apply_patch(parent.id, patch, transform_family="memory_pipeline", shape_id="L04")
            self.assertEqual(candidate.shape_id, "L04")
            self.assertEqual(candidate.manifest["provenance"]["shape_scope"]["role"], "candidate")


if __name__ == "__main__":
    unittest.main()
