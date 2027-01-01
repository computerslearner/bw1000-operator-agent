"""Cross-branch guards are primary controls, never evidence for promoting the edited group."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agent import hip_forge_promotion as gate
from agent.hip_forge_schedule import Ledger, Limits, StopBudget
from agent.hip_forge_search import summarize


class SeparationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = {"shapes": {"stable": {"status": "gain"}, "noisy": {
            "status": "unstable", "speedups": [3., 3., 3.], "max_iqr": .15, "aa_drift": .02}}}

    def windows(self, name, *, spike=4., variation=.012):
        path = self.root / name
        path.mkdir()
        runs = []
        for i in range(5):
            report = path / f"{i}.json"
            def side(us):
                return {"wall_group_mean_us": {"samples_us": us}}
            row = {"shape_id": "noisy", "reference": side([12.] * 15),
                   "candidate": side([11.8] * 15 if i < 2 else [4.] * 14 + [spike if i == 4 else 4.])}
            report.write_text(json.dumps({"timing": {"shapes": [row]}}))
            runs.append({"report": {"path": str(report)}, "summary": {"shapes": {
                "noisy": {"candidate": {"relative_iqr": .15 if i < 2 else variation}}}}})
        (path / "five_windows.json").write_text(json.dumps(runs))

    def decision(self, *, repeat=False, c0=("noisy",)):
        return gate.separate_c0(self.root, "vs-parent", self.raw, set(self.raw["shapes"]), set(c0),
                                first=self.raw if repeat else None)

    def test_mixed_gain_with_noisy_c0_retains_raw_status_and_both_complete_passes(self):
        self.windows("vs-parent")
        self.windows("vs-parent-repeat")
        proof = self.decision(repeat=True)
        self.assertEqual(set(proof), {"noisy"})
        self.assertEqual(proof["noisy"]["samples"], [210, 90])
        self.assertAlmostEqual(proof["noisy"]["lower_ratio"], 11.8/4)
        self.assertEqual(self.raw["shapes"]["noisy"]["status"], "unstable")
        self.assertFalse(self.decision(c0=()))
        self.raw["shapes"]["stable"]["status"] = "loss"
        self.assertFalse(self.decision())

    def test_repeat_cannot_erase_a_slow_group_or_unstable_challenger(self):
        self.windows("vs-parent", spike=11.9)
        self.windows("vs-parent-repeat")
        self.assertFalse(self.decision(repeat=True))
        self.windows("vs-anchor", variation=.041)
        self.assertFalse(gate.separate_c0(self.root, "vs-anchor", self.raw, set(self.raw["shapes"]), {"noisy"}))

    def test_noisy_unchanged_control_needs_both_complete_passes_and_all_wall_groups(self):
        for name in ("vs-parent", "vs-parent-repeat"):
            self.windows(name, spike=4.)
            p = self.root / name / "five_windows.json"
            runs = json.loads(p.read_bytes())
            for i, w in enumerate(runs):
                w["summary"]["shapes"]["noisy"]["reference"] = {"relative_iqr":.07}
                if i >= 2:
                    report = Path(w["report"]["path"])
                    raw = json.loads(report.read_bytes())
                    raw["timing"]["shapes"][0]["candidate"]["wall_group_mean_us"]["samples_us"] = [12.]*15
                    report.write_text(json.dumps(raw))
            p.write_text(json.dumps(runs))
        def control(v):
            return {"shapes":{"noisy":dict(status="unstable",speedups=[v,1.,1.003],aa_drift=.02)}}
        def proof(first):
            return gate.c0_control_proof(self.root,"vs-parent",control(1.),"noisy",first=first)
        self.assertEqual([x["samples_per_side"] for x in proof(control(.995))],[45,45])
        self.assertFalse(proof(control(.97)))
        report = self.root / "vs-parent" / "3.json"
        raw = json.loads(report.read_bytes())
        raw["timing"]["shapes"][0]["candidate"]["wall_group_mean_us"]["samples_us"][-1] = 30.
        report.write_text(json.dumps(raw))
        self.assertFalse(proof(control(.995)))


class GuardTests(TestCase):
    def play(self, *, a="gain", b="flat", c="flat", later=False, rechecks=0, dual=True, split=False,
             watch=(), mixed=False, separation=False, controls=False, reload_cross=False):
        def measured(key, one, two, three):
            return dict(candidate_id=key, pci="card", input_hash="inp", environment_id="E",
                        report=key, report_sha256="h", wall={"A": one, "B": two, "C": three})
        parent = measured("p", 1., 2., 3.)
        first = measured("x", 2., 1.8, 3.)
        reload = measured("x", 2., 1.8, 2.5 if later else 3.)
        anchor = measured("base", 1., 2., 3.) if dual else parent
        if split:
            first["wall"]["B"] = reload["wall"]["B"] = 1.4
        if mixed:
            first["wall"]["B"] = reload["wall"]["B"] = 4.
        if reload_cross:
            reload["wall"]["B"] = 1.4
        called = []
        results = {}
        def pair(engine, left, trial, targets, path, **kw):
            called.append((path.name, sorted(targets)))
            status = {"A": a, "B": b, "C": c}
            results[path] = {"shapes": {s: {"status": status[s], "gate": .03, "speedups": [{
                "gain": 1.2, "loss": .85, "flat": 1., "unstable": 1.05}[status[s]]] * 3} for s in targets}}
            return results[path]
        def graphs(_, key):
            return {k: dict(graph_sha256=(key if k == "A" or (mixed and k == "B" and key == "x") else k),
                            code_and_launch_sha256=(key if k == "A" else k)) for k in "ABC"}
        with ExitStack() as stack:
            d = Path(stack.enter_context(TemporaryDirectory()))
            ok = SimpleNamespace(passed=True)
            edited = "ABC" if split else ("AB" if mixed else "A")
            for name, opts in dict(affected=dict(return_value=set(edited)), task_shapes=dict(return_value=[]),
                                   verify_routes=dict(side_effect=graphs), graph_map=dict(side_effect=lambda key: graphs(None,key)),
                                   read=dict(side_effect=lambda v: v),
                                   evaluate=dict(side_effect=[(first, ok), (reload, ok)]),
                                   measure=dict(side_effect=pair), replay=dict(side_effect=results.__getitem__),
                                   restore=dict(return_value=("x", first)),
                                   snapshot=dict(return_value={"snapshot_id": "x"})).items():
                stack.enter_context(patch.object(gate, name, **opts))
            data = gate.challenge(engine=SimpleNamespace(store=None),
                                  parent=SimpleNamespace(task_key="demo", custom_splits=()),
                                  parent_eval=parent, anchor_eval=anchor,
                                  trial=SimpleNamespace(custom_splits=(1,) if split else ()),
                                  rechecks=rechecks, folder=d / "case", watch=watch,
                                  context={"arm":"M2", "c0_separation": separation,"c0_controls":controls}
                                  if split or watch or mixed or controls else {})
            self.assertTrue((d / "case/targets.json").is_file())
        return data, called

    def test_unchanged_control_is_not_a_gain_and_cannot_cross_a_protected_threshold(self):
        with patch.object(gate,"c0_control_proof",return_value=[{"samples_per_side":45}]):
            active = dict(b="unstable", controls=True, separation=True)
            result, calls = self.play(**active)
            self.assertTrue(result["promote"])
            self.assertEqual(result["parent_pair"]["shapes"]["B"]["status"],"unstable")
            self.assertEqual(result["local_gains"],["A"])
            self.assertEqual(list(summarize(result)["c0_controls"]["vs-parent"]),["B"])
            self.assertEqual(calls,[("vs-parent",["A","B"]),("vs-anchor",["A"])])
            self.assertFalse(self.play(**active,reload_cross=True)[0]["promote"])
            self.assertFalse(self.play(**active,split=True)[0]["promote"])
            self.assertFalse(self.play(b="loss",controls=True,separation=True)[0]["promote"])

    def test_mixed_proof_applies_to_both_pairs_without_changing_durable_classification(self):
        self.assertFalse(self.play(mixed=True, b="unstable")[0]["promote"])
        with patch.object(gate, "separate_c0", return_value={"B": {"lower_ratio": 2.}}) as check:
            result, calls = self.play(mixed=True, b="unstable", separation=True)
        self.assertTrue(result["promote"])
        self.assertEqual([call.args[4] for call in check.call_args_list], [{"B"}, {"A", "B"}])
        self.assertEqual(calls, [("vs-parent", ["A", "B"]), ("vs-anchor", ["A", "B"])])
        self.assertEqual(summarize(result)["statuses"]["B"], "unstable")
        self.assertEqual(set(summarize(result)["c0_separation"]), {"vs-parent", "vs-anchor"})
        self.assertTrue(result["reload_verdict"]["promote"])

    def test_split_checks_whole_domain_but_rewards_only_changed_device_paths(self):
        data, calls = self.play(split=True)
        self.assertEqual(calls, [("vs-parent", list("ABC")), ("vs-anchor", list("ABC"))])
        self.assertTrue(data["promote"])
        self.assertEqual(data["affected"], ["A"])
        self.assertEqual(data["local_gains"], ["A"])
        for other in ("unstable", "loss"):
            self.assertFalse(self.play(split=True, b=other)[0]["promote"])
        self.assertFalse(self.play(split=True, a="flat", b="gain")[0]["promote"])

    def test_split_distinguishes_unmodified_observer_from_alert_and_real_loss(self):
        # C has identical device graph, no sequential alert, no role in A's gain.
        data, calls = self.play(split=True, c="unstable")
        self.assertTrue(data["promote"])
        self.assertEqual(data["parent_pair"]["shapes"]["C"]["status"],"unstable")
        self.assertEqual(data["local_gains"],["A"])
        self.assertEqual(calls, [("vs-parent", list("ABC")), ("vs-anchor", list("ABC"))])
        self.assertFalse(self.play(split=True, c="unstable", later=True)[0]["promote"])
        self.assertFalse(self.play(split=True, c="loss")[0]["promote"])

    def test_primary_proof_excludes_extra_guard_from_scoring(self):
        data, calls = self.play()
        self.assertEqual(calls, [("vs-parent", ["A", "B"]), ("vs-anchor", ["A"])])
        self.assertTrue(data["promote"])
        self.assertEqual(data["rechecks"], 0)
        self.assertEqual(summarize(data)["statuses"], {"A": "gain"})
        data, calls = self.play(a="flat", b="gain")
        self.assertFalse(data["promote"])
        self.assertEqual(len(calls), 1)
        self.assertFalse(data["local_gains"])

    def test_new_reload_alerts_still_need_fresh_windows(self):
        blocked, _ = self.play(later=True)
        self.assertFalse(blocked["promote"])
        self.assertEqual(blocked["reasons"], ["unresolved_cross_branch_slowdown"])
        checked, calls = self.play(later=True, rechecks=1)
        self.assertTrue(checked["promote"])
        self.assertEqual(calls[-1], ("vs-unchanged", ["C"]))
        self.assertEqual(checked["rechecks"], 1)

    def test_predeclare_previous_reload_alert_in_the_next_direct_pair(self):
        checked, calls = self.play(later=True, watch=["C"])
        self.assertTrue(checked["promote"])
        self.assertEqual(calls, [("vs-parent",list("ABC")), ("vs-anchor",["A"])])
        self.assertEqual(checked["rechecks"],0)
        self.assertEqual(checked["local_gains"],["A"])

    def test_guard_failure_cannot_be_averaged_out_or_retried_after_loss(self):
        for b in ("loss", "unstable"):
            with self.subTest(status=b):
                data, calls = self.play(b=b, rechecks=1)
                self.assertFalse(data["promote"])
                self.assertEqual(len(calls), 1 + int(b == "unstable"))
                self.assertEqual(data["local_gains"], ["A"])
                self.assertEqual(data["reasons"], ["early_cross_branch_not_preserved"])
        self.assertFalse(gate.checked_subset({"shapes": {}}, {"B": {}}))

    def test_reserve_primary_scope_dual_challenge_and_one_possible_recheck(self):
        costs = Ledger(Limits(8, 32, 100000, 1000, 100, 100, 120, 290))
        costs.check_round(4, dual=True, domain_size=10)
        costs.shape_windows += 1
        with self.assertRaisesRegex(StopBudget, "shape_windows"):
            costs.check_round(4, dual=True, domain_size=10)
        costs.rechecks = 2
        costs.check_round(4, dual=True, domain_size=10)
        with self.assertRaises(ValueError):
            costs.check_round(4, dual=False, domain_size=1)
