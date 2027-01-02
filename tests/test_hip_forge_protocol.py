"""Verify Q07 membership, confidentiality, paired order and independent resource ceilings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent.hip_forge_generation import digest, save
from agent.hip_forge_protocol import ChargedGenerator, allowances, arms, cohort, plan, private_draws, within_budget
from agent.hip_forge_schedule import StopBudget
from agent.hip_forge_search import protection


class CohortTests(unittest.TestCase):
    def test_registered_main_placements(self):
        cfg=cohort()
        self.assertEqual(cfg["separation"],"checkpoint_d")
        for row in cfg["tasks"].values():
            self.assertEqual(row["pci"],{6:"0000:bf:00.0",7:"0000:9e:00.0"}[row["card"]])
            self.assertEqual(row["safety"],"q08-d-main/observations/q02")

    def test_sealed_panel_order_and_budget(self):
        config = cohort()
        self.assertNotIn("draws", config)
        n = total = 0
        for task in config["tasks"]:
            b = allowances(config, task)
            limits = b["search"]
            self.assertEqual(limits["rounds"], 2 * b["groups"] + 4)
            self.assertGreaterEqual(limits["builds"], 2*limits["shape_windows"]+40*limits["rounds"]+20)
            self.assertGreater(limits["seconds"], limits["final_seconds"])
            self.assertTrue(4 <= config["tasks"][task]["card"] <= 7)
            for index in range(3):
                a = arms(config, task, index)
                n += len(a)
                total += limits["rounds"] * len(a)
                self.assertIn("M", a)
                self.assertNotIn("S", a)
        self.assertEqual((n, total), (54, 774))
        self.assertEqual([arms(config, config["core"][0], i)[0] for i in range(3)], ["M", "K", "F"])
        with self.assertRaises(ValueError):
            arms(config, "holdout", 0)

    def test_foreign_run_rejected_before_writing(self):
        config = cohort()
        key = config["core"][0]
        placement = config["tasks"][key]
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve() / "test-run/repo"
            axis = root.parent / "observations/q07" / (key + "-d0-")
            args = dict(index=0, task=key, seed=None, card=placement["card"], mode="body", max_tokens=4096,
                        experiment="generation", profile_initial=True, commit="deploy",
                        safety=str(root.parent.parent / placement["safety"]), out=str(axis)+"origin")
            with patch("agent.hip_forge_protocol.private_draws", return_value=[1, 2, 3]):
                request = plan(args, root)
                self.assertEqual(request["seed"], 1)
                for kw in (dict(mode="raw"), dict(profile_initial=False), dict(seed=1),
                           dict(max_tokens=4097), dict(card=2), dict(out=folder), dict(safety=folder)):
                    with self.assertRaises(ValueError):
                        plan({**args, **kw}, root)
                start = Path(args["out"])
                ctx = dict(commit="deploy", task_key=key, seed=1, pci=placement["pci"], cohort=digest(config))
                save(start / "result.json", {"context": ctx, "within_budget": True})
                spec = dict(args, experiment="search", profile_initial=False, arm="M",
                            start=str(start), out=str(axis)+"M")
                self.assertEqual(plan(spec, root)["arm"], "M")
                with self.assertRaises(FileNotFoundError):
                    plan(dict(spec, arm="K", out=str(axis)+"K"), root)
                for change in (dict(arm="S"), dict(start=str(axis)+"K"), dict(out=str(axis)+"F")):
                    with self.assertRaises(ValueError):
                        plan({**spec, **change}, root)

    def test_draw_hash_and_usage_guard(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "draws.json"
            p.write_text(json.dumps({"protocol": "test", "draws": [2, 4, 7]}))
            with self.assertRaises(ValueError):
                private_draws({"sampling_sha256": "wrong"}, p)
            inner = Mock(timeout_s=900)
            clock = [0.]
            bounds = {"seconds": 420, "requests": 5, "tokens": 96000}
            gen = ChargedGenerator(inner, bounds, 0, clock=lambda: clock[0])
            args = dict(receipt_dir=Path(folder), user_payload={}, system_prompt="contract", max_tokens=4096)
            with self.assertRaises(StopBudget):
                gen.invoke(**{**args, "user_payload": {"request": "a"*96000}})
            self.assertEqual(gen.requests, 0)
            gen.invoke(**args)
            self.assertTrue(gen.unknown)
            self.assertFalse(within_budget(bounds, gen.accounting(), 2.))
            with self.assertRaises(StopBudget):
                gen.invoke(**args)
            save(Path(folder) / "request-state.json", dict(prompt_tokens=120, completion_tokens=400))
            good = ChargedGenerator(inner, bounds, 0, clock=lambda: clock[0])
            good.invoke(**args)
            self.assertEqual(good.tokens, 520)
            self.assertTrue(within_budget(bounds, good.accounting(), 2.))
            self.assertFalse(within_budget(bounds, good.accounting(), 420.1))
            clock[0] = 300.
            with self.assertRaises(StopBudget):
                good.invoke(**args)

    def test_thresholds_survive_noise_and_other_promotions(self):
        history = [{"promote": True, "confirmed_speed": {"A": 1.6}},
                   {"promote": False, "confirmed_speed": {"A": 9}},
                   {"promote": True, "confirmed_speed": {"B": 2.0}}]
        self.assertEqual(protection({"wall": {"A": 1.1, "B": 2.5}}, history), {"A": 1.6, "B": 2.5})
