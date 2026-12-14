import ast
import sys
import unittest
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1] / "harness_v5"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from reduce_resource_estimator import estimate_reduce_resources
from reduce_composer import compose_reduce_source
from structural_validator import validate_week5_proposal

FAKE_PARENT = '''
import torch
import tilelang
import tilelang.language as T

def build(m, n, *, block=256, threads=128):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    @T.prim_func
    def kernel(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(block):
                acc = T.Cast("float32", 0.0)
                for step in T.serial((n + block - 1) // block):
                    col = step * block + lane
                    if col < n:
                        acc = acc + X[row, col]
                partial[lane] = acc
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]
    return tilelang.compile(kernel, target={"kind": "hcu", "mcpu": arch})
'''


class ReduceArchReformTests(unittest.TestCase):
    def test_estimator_flags_r07_cu_underfill_and_single_wave_sync_free(self):
        est = estimate_reduce_resources(m=4, n=16384, strategy="reg_unroll", threads=64, unroll=4)
        self.assertTrue(est["feasible"])
        self.assertFalse(est["cross_wave_sync"])
        self.assertEqual(est["lds_bytes"], 0)
        self.assertTrue(any("CU underfill" in w for w in est["warnings"]))

    def test_estimator_warns_two_stage_launch_overhead(self):
        est = estimate_reduce_resources(m=4, n=16384, strategy="two_stage_split", threads=256, unroll=1, split_k=16)
        self.assertTrue(est["feasible"])
        self.assertEqual(est["grid_blocks"], 64)
        self.assertEqual(est["launch_count"], 2)
        self.assertTrue(any("Launch overhead" in w for w in est["warnings"]))

    def test_estimator_rejects_illegal_threads_or_lds(self):
        est = estimate_reduce_resources(m=4, n=16384, strategy="reg_unroll", threads=2048, unroll=2)
        self.assertFalse(est["feasible"])

    def test_composer_generates_valid_source_passing_week5_preflight(self):
        src = compose_reduce_source(
            low_m_cfg={"strategy": "reg_unroll", "threads": 512, "unroll": 4},
            high_m_cfg={"strategy": "reg_unroll", "threads": 64, "unroll": 4},
            cu_threshold_rows=80,
        )
        ast.parse(src)
        self.assertNotIn("from __future__ import annotations", src)
        self.assertNotIn("4097", src)
        self.assertNotIn("16384", src)
        ok, errs, _ = validate_week5_proposal(
            FAKE_PARENT,
            src,
            {
                "parent_evidence_ids": ["monday_parent_baselines", "pmc_reduce_R07"],
                "bottleneck_hypothesis": "R07 has only 4 rows (CU underfill) while R06 has 128 rows; per-regime unrolled single-reduce dispatch eliminates cross-wave sync on R06 and increases wave concurrency on R07.",
                "expected_metric_change": "Lower kernel latency on R06 and R07 while keeping allreduce_count=1 and zero tail regression.",
                "falsification": "If 3-window paired full-call wall stays within 3% gate or regresses on any shape, retain parent.",
                "mechanism_family": "hybrid_structural",
            },
            {"monday_parent_baselines", "pmc_reduce_R07"},
        )
        self.assertTrue(ok, f"Expected preflight pass, got errors: {errs}")

    def test_composer_supports_shared_vec_and_two_stage_split(self):
        src = compose_reduce_source(
            low_m_cfg={"strategy": "shared_vec", "threads": 256, "unroll": 4},
            high_m_cfg={"strategy": "two_stage_split", "threads": 128, "unroll": 1, "split_k": 4},
            cu_threshold_rows=80,
        )
        ast.parse(src)
        self.assertIn("T.copy", src)
        self.assertIn("reduce_merge", src)

    def test_hip_direct_module_passes_week5_preflight_and_reports_vec4_and_shfl(self):
        week5_root = Path(__file__).resolve().parents[2]
        if str(week5_root) not in sys.path:
            sys.path.insert(0, str(week5_root))
        from opt_engine.hip_direct_backend import compose_hip_reduce_module_source
        from structural_validator import audit_compiled_hip

        src = compose_hip_reduce_module_source(
            low_m_short_cfg={"threads": 256, "unroll_vec4": 1, "use_vec4": True},
            low_m_long_cfg={"threads": 512, "unroll_vec4": 1, "use_vec4": True},
            high_m_short_cfg={"threads": 256, "unroll_vec4": 1, "use_vec4": True},
            high_m_long_cfg={"threads": 256, "unroll_vec4": 1, "use_vec4": True},
            cu_threshold_rows=80,
        )
        ast.parse(src)
        ok, errs, _ = validate_week5_proposal(
            FAKE_PARENT,
            src,
            {
                "parent_evidence_ids": ["monday_parent_baselines", "pmc_reduce_R07"],
                "bottleneck_hypothesis": "TileLang emits global_vec_loads=0 and host wrapper overhead on 9 us short kernels; switch to HIP-Direct float4 alignment peeling + wave64 __shfl_xor.",
                "expected_metric_change": "Reduce wall latency on R05/R06/R07 by >40% with global_vec_load_count>0 and wave_shfl_count>0.",
                "falsification": "If any shape fails 20 correctness checks or regresses in 3-window paired benchmark, reject.",
                "mechanism_family": "vectorized_load_aligned",
            },
            {"monday_parent_baselines", "pmc_reduce_R07"},
        )
        self.assertTrue(ok, f"Expected HIP-Direct module to pass preflight, got: {errs}")
        audit = audit_compiled_hip(src, claimed_mechanism="vectorized_load_aligned")
        self.assertGreater(audit["global_vec_load_count"], 0)
        self.assertGreater(audit["wave_shfl_count"], 0)
        self.assertEqual(audit["claim_mismatches"], [])


if __name__ == "__main__":
    unittest.main()
