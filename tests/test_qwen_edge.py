import unittest
from collections import Counter

from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from scripts.qwen_edge import FAMILY, OPTIONS, make_edge
from scripts.run_qwen_edge import PROBES, SPEC, TASK


class EdgeTests(unittest.TestCase):
    def test_output_mapping_and_shared_memory(self):
        for name, (size, depth) in OPTIONS.items():
            v = make_edge(name, FAMILY)
            copies = size // 32
            self.assertEqual(size * (depth // 4), 256)
            self.assertLessEqual(2 * 2 * size * (depth // 4 + 1) * 8, 65536)
            for m, n, k in PROBES:
                p = v.launch_spec.resolve_for_dims(["M", "N", "K"], [m, n, k], 3)
                self.assertEqual(p["block"], [256, 1, 1])
                writers = Counter()
                for bx in range(p["grid"][0]):
                    for by in range(p["grid"][1]):
                        for tid in range(256):
                            for i in range(copies):
                                for j in range(copies):
                                    for l in range(4):
                                        row = bx * size + (tid // 128 * copies + i) * 16 + 4 * l + tid % 64 // 16
                                        col = by * size + (tid // 64 % 2 * copies + j) * 16 + tid % 16
                                        if row < m and col < n:
                                            writers[row, col] += 1
                self.assertEqual(len(writers), m * n)
                self.assertEqual(set(writers.values()), {1})

    def test_k_terms_once_including_zero_main_loop(self):
        for size, depth in OPTIONS.values():
            for k in range(1, 3 * depth + 2):
                rest = k % depth
                stages = k // depth + (rest > 4)
                terms = [x for x in range(stages * depth) if x < k]
                if rest <= 4:
                    terms.extend(range(k - rest, k))
                self.assertEqual(terms, list(range(k)))

    def test_preflight_and_restricted_family(self):
        abi = build_task_abi_contract(TASK, shape_spec=SPEC)
        for name in OPTIONS:
            v = make_edge(name, FAMILY)
            self.assertNotIn("@", v.hip_source)
            self.assertTrue(preflight_hip_variant(abi, v, [], extra_probe_dims=PROBES).passed)
        with self.assertRaises(ValueError):
            make_edge("edge32", "wide_long_k")
