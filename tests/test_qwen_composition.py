import unittest
from unittest.mock import patch

from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant, MultiShapePortfolio
from scripts.confirm_qwen_stability import key, mix


def variant(rid, src):
    return HIPRegimeVariant(rid, src, HIPLaunchSpec("kernel", (64, 1, 1), ("M", 1, 1)), "fixture")


def portfolio(variants, splits=()):
    return MultiShapePortfolio("rmsnorm_v1", "contract", "shape", "G0", "", None,
                               variants, custom_splits=splits)


def route(p, row):
    return p.variants[row["hist"] if p.custom_splits else row["parent"]]


class CompositionTests(unittest.TestCase):
    @patch("scripts.confirm_qwen_stability.route", side_effect=route)
    def test_keep_unqualified_and_skip_conflicting_history(self, _):
        parent = portfolio({k: variant(k, "old") for k in "abc"})
        history = portfolio({k: variant(k, k) for k in "xyz"}, ({"child": "x"},))
        groups = {k: [dict(shape_id=str(i), parent=k, hist=h) for i, h in enumerate(ids)]
                  for k, ids in zip("abc", ["xx", "yz", "z"])}
        assessment = {"regimes": {k: {"recommend_history": k != "c"} for k in "abc"}}
        result, changed, skipped = mix(parent, history, groups, assessment)
        self.assertEqual(changed, {"a": ["0", "1"]})
        self.assertIn("b", skipped)
        self.assertEqual(key(result.variants["a"]), key(history.variants["x"]))
        self.assertEqual(result.variants["a"].regime_id, "a")
        for k in "bc":
            self.assertEqual(result.variants[k], parent.variants[k])
        self.assertEqual(parent.variants["a"].hip_source, "old")

    @patch("scripts.confirm_qwen_stability.route", side_effect=route)
    def test_equivalent_route_is_not_a_new_candidate(self, _):
        p = portfolio({"a": variant("a", "same")})
        groups = {"a": [dict(shape_id="M04", parent="a", hist="a")]}
        _, chosen, skipped = mix(p, p, groups, {"regimes": {"a": {"recommend_history": True}}})
        self.assertFalse(chosen)
        self.assertIn("a", skipped)
