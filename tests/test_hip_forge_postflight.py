"""The reporting pass must not count blocked gains or missing pairs as delivered wins."""
from unittest import TestCase

from analysis.hip_forge_postflight import explain, pair_summary, sensitivity
from analysis.hip_forge_safety import gate


class Postflight(TestCase):
    def test_precheck_is_counted_even_when_the_same_turn_recovers(self):
        rows = [dict(round=1, promote=False, reasons=["precheck_duplicate_knobs"], retained=[]),
                dict(round=2, promote=True, reasons=[], retained=["A"])]
        guard = dict(stall_cooldowns=1, precheck_duplicate_knobs=3, early_stop_stalled=True)
        result = explain(rows, guard=guard)
        for k, v in guard.items():
            self.assertEqual(result["counts"][k], v)
        self.assertEqual(result["rejections"], {"precheck_duplicate_knobs": 1})
        self.assertEqual(result["counts"]["promoted"], 1)
        rows[0]["precheck_duplicate_knobs"] = 2
        rows[1]["precheck_duplicate_knobs"] = 1
        self.assertEqual(explain(rows)["counts"]["precheck_duplicate_knobs"], 3)

    def test_safety_exclusion_preserves_observations(self):
        keys = {f"task-d0-{arm}": arm for arm in ("origin", "M", "F", "K")}
        pair = dict(task="task", index=0, status="measured", final=1.3, eight=1.1)
        panel = dict(receipts=keys, paired=[dict(pair, other="K"), dict(pair, other="F")],
                     conditions={"hits": True}, meets_development_gates=True)
        records = {k: dict(clear=True, trials=[], selected=[], receipt=h) for k, h in keys.items()}
        trial = {"evaluated": False, "installed": False}
        records["task-d0-F"]["trials"] = [trial]
        self.assertTrue(gate(panel, records)["eligible"])
        trial["evaluated"] = True
        reviewed = gate(panel, records)
        self.assertFalse(reviewed["eligible"])
        self.assertEqual(reviewed["flagged"], ["task-d0-F"])
        self.assertEqual(reviewed["measured_pairs"]["F"]["final"]["n"], 0)
        self.assertEqual(reviewed["measured_pairs"]["K"]["final"]["n"], 1)
        self.assertEqual(panel["paired"][1]["status"], "measured")
        records["task-d0-M"]["selected"] = ["M04"]
        self.assertEqual(gate(panel, records)["measured_pairs"]["K"]["final"]["n"], 0)
        records["task-d0-M"]["receipt"] = "old"
        with self.assertRaises(ValueError):
            gate(panel, records)

    def test_never_count_local_direction_as_adoption(self):
        base = dict(round=1, target="wide", promote=False, retained=[], reasons=["duplicate_device_code"])
        progress = explain([
            base, dict(base, round=2, executed=["S"]),
            dict(base, round=3, statuses={"S": "gain", "L": "unstable"}, reasons=[]),
            dict(base, round=4, statuses={"S": "gain"}, reasons=["unresolved_cross_branch_slowdown"]),
            dict(base, round=6, statuses={"L": "gain"}, promote=True, reasons=[], review=True),
            dict(base, round=9, promote=True, reasons=[], review=True, retained=["M"], category="mixed_source_launch"),
            dict(base, round=10, promote=True, reasons=[], review=True, retained=["S"], category="source_pending_review"),
        ])
        self.assertEqual(progress["counts"]["promoted"], 3)
        self.assertEqual(progress["counts"]["extended_retained"], 2)
        self.assertEqual(progress["rejections"], dict(equivalent_to_parent=1, already_seen=1, uncertain=1,
                                                     unchanged_branch=1))
        self.assertEqual(len(progress["direct_gains_not_installed"]), 2)
        self.assertEqual(progress["reversal_review"], [10])

    def test_paired_directions_require_valid_observations(self):
        ok = {"other": "K", "status": "measured", "eight": None, "final": 1.2}
        data = pair_summary([ok, dict(ok, final=.8, eight=1.), dict(ok, status="unresolved", final=8.),
                             {"other": "F", "status": "no_common_C0"}])
        self.assertEqual(data["K"]["eight"]["n"], 1)
        self.assertAlmostEqual(data["K"]["final"]["geomean"], .96 ** .5)
        self.assertEqual(data["K"]["not_measured"], 1)
        self.assertIsNone(data["F"]["final"]["median"])

    def test_precision_sensitivity_is_task_weighted_and_separate(self):
        base = dict(environment="dev", full_call_us={"a": 1., "b": 1.})
        refs = {key: {"stages": {"final": base}} for key in ("r", "s")}
        a = dict(base, task="r", index=0, full_call_us={"a": .25, "b": 100.})
        b = dict(base, task="s", index=0)
        result = sensitivity([a, b], refs, exceptions={"r": ["b"]})
        self.assertFalse(result["decides_gate"])
        self.assertEqual(result["shapes"], 3)
        self.assertAlmostEqual(result["vs_v7"], 2.)
        self.assertEqual(len(a["full_call_us"]), 2)
        for ex in (["b", "a"], ["x"]):
            with self.assertRaises(ValueError):
                sensitivity([a, b], refs, exceptions={"r": ex})
        with self.assertRaises(ValueError):
            sensitivity([a, dict(b, index=1)], refs, exceptions={})
