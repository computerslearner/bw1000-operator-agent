"""Cross-branch guards are primary controls, never evidence for promoting the edited group."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agent import hip_forge_promotion as gate
from agent.hip_forge_schedule import Ledger, Limits, StopBudget
from agent.hip_forge_search import summarize


class GuardTests(TestCase):
    def play(self, *, a="gain", b="flat", c="flat", later=False, rechecks=0, dual=True, split=False, watch=()):
        def measured(key, one, two, three):
            return dict(candidate_id=key, pci="card", input_hash="inp", environment_id="E",
                        report=key, report_sha256="h", wall={"A": one, "B": two, "C": three})
        parent = measured("p", 1., 2., 3.)
        first = measured("x", 2., 1.8, 3.)
        reload = measured("x", 2., 1.8, 2.5 if later else 3.)
        anchor = measured("base", 1., 2., 3.) if dual else parent
        if split:
            first["wall"]["B"] = reload["wall"]["B"] = 1.4
        called = []
        results = {}
        def pair(engine, left, trial, targets, path, **kw):
            called.append((path.name, sorted(targets)))
            status = {"A": a, "B": b, "C": c}
            results[path] = {"shapes": {s: {"status": status[s], "speedups": [{
                "gain": 1.2, "loss": .85, "flat": 1., "unstable": 1.05}[status[s]]] * 3} for s in targets}}
            return results[path]
        def graphs(_, key):
            return {k: dict(graph_sha256=(key if k == "A" else k),
                            code_and_launch_sha256=(key if k == "A" else k)) for k in "ABC"}
        with ExitStack() as stack:
            d = Path(stack.enter_context(TemporaryDirectory()))
            ok = SimpleNamespace(passed=True)
            for name, opts in dict(affected=dict(return_value=set("ABC" if split else "A")), task_shapes=dict(return_value=[]),
                                   verify_routes=dict(side_effect=graphs), graph_map=dict(side_effect=lambda key: graphs(None,key)),
                                   read=dict(side_effect=lambda v: v),
                                   evaluate=dict(side_effect=[(first, ok), (reload, ok)]),
                                   measure=dict(side_effect=pair), replay=dict(side_effect=results.__getitem__),
                                   restore=dict(return_value=("x", first)),
                                   snapshot=dict(return_value={"snapshot_id": "x"})).items():
                stack.enter_context(patch.object(gate, name, **opts))
            data = gate.challenge(engine=SimpleNamespace(store=None),
                                  parent=SimpleNamespace(task_key="demo", custom_splits=()),
                                  parent_eval=parent, anchor_eval=anchor, trial=SimpleNamespace(custom_splits=(1,)),
                                  rechecks=rechecks, folder=d / "case", watch=watch,
                                  context={"arm":"M2"} if split or watch else {})
            self.assertTrue((d / "case/targets.json").is_file())
        return data, called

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
