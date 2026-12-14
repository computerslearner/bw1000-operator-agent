import ast
import unittest

from agent.reduce_width import compete, calibration
from optimization.reduce_panel import geometry as prior_rows
from optimization.reduce_width import (PANELS, BUCKETS, FAMILIES, audit, geometry,
                                       predict, select, specialize)

SOURCE = """import tilelang
import tilelang.language as T
def build(*axes, block=256, threads=128):
    return tilelang.compile(kernel, target=target)
"""


def policy(name):
    return dict.fromkeys(BUCKETS, name)


class WidthTests(unittest.TestCase):
    def test_panels_do_not_reuse_previous_probes(self):
        keys = [k for p in PANELS for k in geometry(p)]
        self.assertEqual(len(keys), 18)
        self.assertEqual(len(set(keys)), 18)
        previous = {"31x257", "65x511", "513x4095", "2047x4097", "4097x1024", "1025x8191"}
        self.assertFalse(set(keys) & previous)
        self.assertEqual(set(keys) & prior_rows().keys(), {"4096x8192"})
        self.assertIn("4096x8192", geometry("dev"))

    def test_launch_and_work_predictions(self):
        for family in FAMILIES:
            for m in (1, 319, 320, 513, 4096, 4097):
                for n in (127, 128, 256, 1003, 2048, 2049, 4095, 4096, 6144, 8191, 8192, 10240, 16384, 16385):
                    route = predict([m, n], policy(family), 80)
                    if m < 320 or m > 4096 or n < 128 or n > 16384 or (n > 4096 and n % 2048):
                        self.assertEqual(route["mechanism"], "fallback")
                        continue
                    rows = route["rows_per_block"]
                    self.assertEqual(route["grid"], (m+rows-1)//rows)
                    self.assertEqual(route["block"]*route["elements_per_thread_per_tile"], rows*route["tile"])
                    self.assertEqual(route["rounds"]*route["tile"], n+route.get("masked_columns", 0))
                    if route["mechanism"] != "masked":
                        self.assertEqual(n % 2048, 0)
                    elif n % 256:
                        self.assertGreater(route["masked_columns"], 0)

    def test_wrap_only_compile_site(self):
        for family in FAMILIES:
            text = specialize(SOURCE, policy(family), 80)
            ast.parse(text)
            self.assertIn("tilelang.compile(_reduce_route((kernel), axes, block, threads), target=target)", text)
            self.assertNotIn("(M, N) ==", text)
            self.assertIn("tile * 256 + j < N", text)
            self.assertEqual("error[0]" in text, family == "guard")
        for bad in ({}, policy("arbitrary")):
            with self.assertRaises(ValueError):
                specialize(SOURCE, bad, 80)
        with self.assertRaises(ValueError):
            specialize(SOURCE + "\ndef _width_class(): pass\n", policy("group"), 80)

    def test_different_graph_required_and_exact_fallback(self):
        k = "769x1003"
        cases = {k: geometry("transfer")[k]}
        call = dict(symbol="masked_kernel", args=[0, 1], grid=[193, 1, 1], block=[256, 1, 1])

        def package(binary):
            return {k: dict(cases[k], graph=dict(calls=[call.copy()], workspace=[], binaries=[binary]))}

        g0, child = package("a"), package("b")
        audit(g0, child, cases, policy("wave"), 80)
        audit(g0, g0, cases, policy("g0"), 80)
        with self.assertRaises(ValueError):
            audit(g0, g0, cases, policy("wave"), 80)
        with self.assertRaises(ValueError):
            audit(g0, child, cases, policy("g0"), 80)
        child[k]["graph"]["calls"][0]["grid"][0] -= 1
        with self.assertRaises(ValueError):
            audit(g0, child, cases, policy("wave"), 80)

    def test_numerical_repair_cannot_win_speed_credit(self):
        rows = {f: {k: {"status": "flat", "speedups": [1.0]*3} for k in geometry("dev")}
                for f in FAMILIES}
        for obs in rows.values():
            obs["4096x8192"] = {"status": "invalid_g0"}
        rows["wave"]["3072x256"] = {"status": "gain", "speedups": [1.6]*3}
        rows["wave"]["3584x1024"] = {"status": "loss", "speedups": [.7]*3}
        rows["group"]["3072x256"] = {"status": "gain", "speedups": [1.4]*3}
        result, why = select(rows, 80)
        self.assertEqual(result, dict(short="group", tail="g0", wide="g0", long="guard"))
        self.assertIsNone(why["long"]["eligible_min_median"])
        rows["guard"]["512x12288"] = {"status": "quality_failed"}
        self.assertEqual(select(rows, 80)[0]["long"], "g0")

    def test_no_pair_for_bad_reference_or_fallback(self):
        keys = ("bad", "fallback", "ok", "miss", "bad_probe")
        launch = {k: dict(mechanism="fallback" if k == "fallback" else "fold") for k in keys}
        probes = {k: {"checks": dict(g0=True, selected=k != "bad_probe", torch=True)} for k in keys}
        evidence = {"g0": {}, "selected": {"launch": launch}}
        masks = {"g0": {k: k != "bad" for k in keys}, "selected": {k: k != "miss" for k in keys}}
        pairs, results = compete(evidence, masks, probes, "transfer")
        self.assertEqual(list(pairs["bad"]), ["pytorch"])
        self.assertEqual(list(pairs["fallback"]), ["pytorch"])
        self.assertEqual(set(pairs["ok"]), {"pytorch", "selected"})
        self.assertNotIn("miss", pairs)
        self.assertNotIn("bad_probe", pairs)
        self.assertEqual(results["selected"]["bad"], {"status": "invalid_g0"})

    def test_noise_is_symmetric_and_frozen(self):
        def run(r):
            return {"summary": {"shapes": {"a": {"speedup": r}}}}
        self.assertAlmostEqual(calibration([run(1.01), run(1/1.02)], "a"), .06)
        self.assertAlmostEqual(calibration([run(1), run(1)], "a"), .03)
        with self.assertRaises(ValueError):
            calibration([run(float("nan"))], "a")
