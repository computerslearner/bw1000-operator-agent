"""All counterbalanced positions count, including outliers on either timing side."""
from copy import deepcopy
from unittest import TestCase

from analysis.hip_forge_variation import AFFINITY, SHAPES, relative_iqr, summarize_positions


class Variation(TestCase):
    def test_inclusive_quartiles(self):
        self.assertAlmostEqual(relative_iqr(range(1, 16)), 7 / 8)

    def test_balanced_order_and_fixed_denominator(self):
        items = [{"cpu": cpu, "shapes": {s: {"wall": [.04] * 10, "event": [.12] * 10, "status": "flat",
                                             "aa_drift": .02} for s in SHAPES}} for cpu in AFFINITY]
        items[3]["shapes"]["M03"]["wall"][-1] = .041
        report = summarize_positions(items)
        self.assertEqual(report["25"]["M03"]["above_4pct"], 1)
        self.assertEqual(report["121"]["M03"]["above_4pct"], 0)
        self.assertEqual(report["25"]["L04"]["sides"], 20)
        for changed in (items[:3], sorted(items, key=lambda r: r["cpu"])):
            with self.assertRaisesRegex(ValueError, "counterbalancing"):
                summarize_positions(changed)
        short = deepcopy(items)
        short[0]["shapes"]["M02"]["event"].pop()
        with self.assertRaisesRegex(ValueError, "partial"):
            summarize_positions(short)
