import ast
import unittest

from agent.schedule_policy import available, shortlist, validate
from optimization.shape_program import specialize
from optimization.shape_registry import load_shape_spec, task_shapes


class ScheduleTests(unittest.TestCase):
    def test_replay_rejects_mismatched_source_or_cpu(self):
        from analysis.schedule_ablation import replay
        from types import SimpleNamespace
        from unittest.mock import patch
        trial = SimpleNamespace(base=dict(device="d", inputs="same", launch_binding="prepared"))
        run = dict(label="control-1", report={})
        with patch("analysis.schedule_ablation.bound"), patch("analysis.schedule_ablation.read") as read:
            for cpu, second in (([16], "child"), ([17], "base")):
                read.return_value = dict(**trial.base, cpu_affinity=cpu, input_reports=[
                    dict(source_candidate_id="base"), dict(source_candidate_id=second)])
                with self.assertRaisesRegex(ValueError, "pair changed"):
                    replay([run], trial, "base", "child")

    def test_pytorch_target_excludes_unstable_repeats(self):
        from analysis.schedule_ablation import metrics
        row = dict(status="gain", g0=[1.8, 1.9, 2.0], action="row128", pytorch=[2, 2, 2],
                   pytorch_relative_iqr=[.02, .11, .02], meets_both=False)
        self.assertFalse(metrics(row)["pt_pass"])
        row["pytorch_relative_iqr"][1] = .10
        self.assertTrue(metrics(row)["pt_pass"])

    def test_full_space_and_no_repeated_action(self):
        fallback = []
        count = 0
        for row in load_shape_spec()["tasks"]:
            task = row["task_key"]
            dims = {r["shape_id"]: r["values"] for r in task_shapes(task)}
            count += len(dims)
            history = []
            for i in range(3):
                menu = available(task, dims, history)
                if not i:
                    fallback.extend((task, k) for k in dims if k not in menu)
                else:
                    self.assertEqual(menu.keys(), history[0]["routes"].keys())
                    for k in menu:
                        self.assertNotIn(history[-1]["routes"][k], menu[k])
                choices = {k: options[0] for k, options in menu.items()}
                validate(choices, menu)
                with self.assertRaises(ValueError):
                    validate({}, menu)
                history.append(dict(routes=choices))
                routes = {tuple(dims[k]): v for k, v in choices.items()}
                text = specialize("def build(*args, **kw):\n    pass\n", task, routes)
                ast.parse(text)
                self.assertIn("def build(", text)
        self.assertEqual(count, 100)
        self.assertEqual(sorted(k for _, k in fallback), ["M04", "M04", "S01", "S01", "S02", "S02"])

    def test_guard_and_intermediate_rounding(self):
        original = "def build(*args, **kw):\n    pass\n"
        with self.assertRaises(ValueError):
            specialize(original, "matmul_v1", {(257, 1025, 513): "mm64x64x32"})
        fused = specialize(original, "matmul_bias_silu_v1", {(128, 2048, 512): "mm64x128x32"})
        self.assertIn("16x16x8f32", fused)
        self.assertIn('c = T.Cast("float16",acc', fused)
        self.assertIn('d = T.Cast("float16", T.Cast("float32", c)', fused)
        norm = specialize(original, "residual_rmsnorm_v1", {(257, 1003): "row128"})
        self.assertIn('T.Cast("float32", T.Cast("float16"', norm)

    def test_config_is_applied_before_parent_cache_lookup(self):
        parent = "def build(*dims, block=256, threads=128):\n    return block,threads\n"
        code = specialize(parent, "silu_fp16_dev_v1", {(256,): "t64v2", (4096,): "t256v4"})
        ns = {}
        exec(code, ns)
        self.assertEqual(ns["build"](256), (128, 64))
        self.assertEqual(ns["build"](4096), (1024, 256))
        self.assertEqual(ns["build"](1003), (256, 128))

    def test_screen_keeps_partial_gain_without_promoting_noise(self):
        def stats(speed, iqr=0.01):
            return dict(speedup=speed, reference=dict(relative_iqr=iqr), candidate=dict(relative_iqr=.01))
        routes = {k: "row128" for k in "abcd"}
        times = dict(a=stats(1.24), b=stats(.95), c=stats(2, .12), d=stats(2))
        gates = [dict(stable=True, min_gain=.03)]*2
        pool, observed = shortlist({}, routes, times, set("abc"), gates)
        self.assertEqual(list(pool), ["a"])
        self.assertFalse(observed["d"][-1])
        times["a"] = stats(1.18)
        next_pool, _ = shortlist(pool, {k:"row256" for k in routes}, times, set("abc"), gates)
        self.assertEqual(next_pool, pool)
        self.assertFalse(shortlist({}, routes, times, set(routes), [dict(stable=False, min_gain=.2)])[0])
