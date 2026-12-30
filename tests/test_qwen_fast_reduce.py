import unittest

from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.qwen_fast_reduce import SPEC, TARGETS, TASK, partition_task_shapes, vector


class PackedTests(unittest.TestCase):
    def test_row_coverage_and_static_gate(self):
        abi = build_task_abi_contract(TASK, shape_spec=SPEC)
        groups = partition_task_shapes(TASK, task_shapes(TASK, spec=load_shape_spec(SPEC)))
        for tpr in (64, 256):
            for rid in TARGETS:
                v = vector(rid, tpr)
                self.assertTrue(preflight_hip_variant(abi, v, groups[rid]).passed)
                self.assertNotIn("double", v.hip_source)
                for m in (1, 3, 4, 5, 257):
                    g = v.launch_spec.resolve_for_dims(["M", "N"], [m, 9], 2)
                    writers = [b * (256 // tpr) + i // tpr for b in range(g["grid"][0])
                               for i in range(256) if i % tpr == 0]
                    self.assertEqual([i for i in writers if i < m], list(range(m)))

    def test_vector_and_scalar_tail_partition(self):
        for n in (1, 7, 8, 9, 256, 1003, 2049, 8192):
            for tpr in (64, 256):
                indices = []
                for lane in range(tpr):
                    for j in range(lane, n // 8, tpr):
                        indices.extend(range(8*j, 8*j+8))
                    if n // 8 * 8 + lane < n:
                        indices.append(n // 8 * 8 + lane)
                self.assertEqual(sorted(indices), list(range(n)))
