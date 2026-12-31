"""No retroactive choice of the best gain, no direct launch changes in a source-only test."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from analysis.hip_forge_recheck import candidate_steps, fixed_contract, nominate
from optimization.hip_multishape import HIPLaunchSpec


class Recheck(TestCase):
    def test_retained_source_only_on_a_released_m(self):
        change = dict(round=1, promote=True, review=True, retained=["a"], category="source_pending_review",
                      action="custom_hip_patch")
        rows = [dict(change, category="mixed_source_launch"), dict(change, retained=[]),
                dict(change, promote=False), change, dict(change, action="instantiate_skeleton")]
        audit = dict(eligible=True, release=True, arm="M", rounds=rows)
        self.assertEqual(candidate_steps(audit), [change])
        for field in ({"eligible": False}, {"arm": "K"}, {"release": False}):
            self.assertEqual(candidate_steps({**audit, **field}), [])

    def test_symbol_only_may_differ(self):
        def port(sym, source, block=64, splits=()):
            launch = HIPLaunchSpec(sym, (block, 1, 1), ("1", "1", "1"), "0")
            variant = SimpleNamespace(launch_spec=launch, source_sha256=source)
            return SimpleNamespace(custom_splits=splits, variants={"__default__": variant})
        a = port("before", "a")
        self.assertTrue(fixed_contract(a, port("new", "b"), "x"))
        self.assertFalse(fixed_contract(a, port("new", "b", 128), "x"))
        self.assertFalse(fixed_contract(a, port("new", "b", splits=("s",)), "x"))
        self.assertFalse(fixed_contract(a, port("new", "a"), "x"))

    @patch("analysis.hip_forge_recheck.fixed_contract", return_value=True)
    @patch("analysis.hip_forge_recheck.reload_change", return_value=(None, None, None, None,
                                                             {"parent": "p", "child": "c", "slot": None}))
    @patch("analysis.hip_forge_recheck.trajectory")
    def test_choose_first_before_later_gains(self, load, restore, same):
        row = dict(round=4, promote=True, review=True, retained=["a"], category="source_pending_review",
                   action="custom_hip_patch", diff="d", target="g")
        state = dict(eligible=True, release=True, arm="M", source="h", rounds=[])
        load.side_effect = [state, dict(state, rounds=[row, dict(row, round=6)])]
        result = nominate("matmul_v1")
        self.assertEqual((result["index"], result["round"]), (1, 4))
        self.assertEqual(load.call_count, 2)
        self.assertEqual(restore.call_count, 1)
