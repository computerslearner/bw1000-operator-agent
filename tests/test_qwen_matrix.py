import unittest
from collections import Counter

from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.run_qwen_matrix import (
    SPEC, TASK, FAMILIES, OPTIONS, choose, make_variant, need_work, partition_task_shapes,
)


class WaveTests(unittest.TestCase):
    def test_launch_and_exactly_one_writer(self):
        for name in OPTIONS[:2]:
            v = make_variant(name, FAMILIES[0])
            for m, n, k in [(1, 1, 1), (17, 33, 15), (32, 64, 16), (65, 67, 19)]:
                p = v.launch_spec.resolve_for_dims(["M", "N", "K"], [m, n, k], 3)
                self.assertEqual(p["block"], [64, 1, 1])
                counts = Counter()
                tm = 1 if name == "direct16" else 2
                for bx in range(p["grid"][0]):
                    for by in range(p["grid"][1]):
                        for lane in range(64):
                            for t in range(tm):
                                for l in range(4):
                                    i = (bx * tm + t) * 16 + 4 * l + lane // 16
                                    for c in range(2):
                                        j = by * 32 + 2 * (lane % 16) + c
                                        if i < m and j < n:
                                            counts[i, j] += 1
                self.assertEqual(len(counts), m * n)
                self.assertEqual(set(counts.values()), {1})

    def test_real_abi_and_unseen_probes(self):
        abi = build_task_abi_contract(TASK, shape_spec=SPEC)
        rows = task_shapes(TASK, spec=load_shape_spec(SPEC))
        groups = partition_task_shapes(TASK, rows)
        for rid in FAMILIES:
            for name in OPTIONS:
                v = make_variant(name, rid)
                report = preflight_hip_variant(abi, v, groups[rid], extra_probe_dims=[[3, 35, 17]])
                self.assertEqual(report.errors, [])
        with self.assertRaises(ValueError):
            make_variant("other", FAMILIES[0])

    def test_scope_includes_whole_family_and_rejects_incomplete(self):
        groups = {FAMILIES[0]: [dict(shape_id="x"), dict(shape_id="y")],
                  "other": [dict(shape_id="z")]}
        metrics = {k: {"vs_pytorch": x} for k, x in zip("xyz", (1.1, 1.6, .9))}
        self.assertEqual(need_work(groups, metrics), {FAMILIES[0]: groups[FAMILIES[0]]})
        del metrics["z"]
        with self.assertRaises(ValueError):
            need_work(groups, metrics)

    def test_worst_case_ranking_and_tie(self):
        def record(ok, values):
            return {"regimes": {"g": {"recommend_history": ok,
                                      "shapes": {"x": {"speedups": values}}}}}
        data = {"a": record(True, [1.4, 1.4, 1.1]), "b": record(True, [1.15] * 3),
                "c": record(False, [2.] * 3), "d": record(True, [1.15] * 3)}
        self.assertEqual(choose(data, ["g"]), {"g": "b"})
        self.assertEqual(choose({"c": data["c"]}, ["g"]), {})
