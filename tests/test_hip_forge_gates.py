"""Independent shape decisions and strict joint verification."""
import copy
import unittest

from optimization.hip_forge_gates import LABELS, assess_individually, control_thresholds
from agent.hip_forge_promotion import inspect_unchanged, preserved
from runner.compare import select_source_shapes


def windows(**ratios):
    runs = []
    for i, label in enumerate(LABELS):
        shapes = {sid: {"speedup": values[i], "reference": {"relative_iqr": .01},
                        "candidate": {"relative_iqr": .01}} for sid, values in ratios.items()}
        runs.append({"label": label, "report": {"sha256": f"hash{i}"}, "summary": {"shapes": shapes}})
    return runs


class ShapeDecisions(unittest.TestCase):
    def setUp(self):
        self.runs = windows(A=[1., 1., 1.09, 1.09, 1.08], B=[1., 1.06, 1., 1.01, 1.],
                            C=[1., 1., .95, .96, .96], D=[1., 1., 1., 1., 1.])

    def test_shape_noise_is_local(self):
        d = assess_individually(self.runs, "ABCD")
        self.assertEqual([d["shapes"][k]["status"] for k in "ABCD"],
                         ["gain", "unstable", "loss", "flat"])
        self.assertEqual(d["legacy"]["shapes"]["A"]["status"], "flat")
        self.assertEqual(d["shapes"]["A"]["gate"], .03)
        self.assertEqual(control_thresholds(self.runs[:2], "ABCD")["B"]["stable"], False)

    def test_unchanged_paths_need_fresh_direct_confirmation(self):
        flags = inspect_unchanged({"wall": {"A": 3.75, "B": 1.51, "C": 2, "D": 3}},
                                  {"wall": {"A": 3.46, "B": 1.48, "C": 1.99, "D": 1.2}},
                                  {"A", "B", "C"})
        self.assertEqual(set(flags), {"A", "B"})
        self.assertEqual(flags["B"]["crossed"], [1.5])
        for v, ok in ((1., True), (.985, False), (.94, False), (1.05, True)):
            runs = windows(A=[1.] * 5, B=[1., 1., v, v, v])
            self.assertEqual(preserved(assess_individually(runs, "AB"), flags), ok)
            self.assertFalse(preserved(assess_individually(runs, "A"), flags))
            runs[2]["summary"]["shapes"]["A"]["candidate"]["relative_iqr"] = 0.041
            self.assertFalse(preserved(assess_individually(runs, "AB"), flags))

    def test_incomplete_and_invalid_evidence(self):
        for runs in (self.runs[:4], self.runs[2:]):
            self.assertEqual(assess_individually(runs, "AB")["shapes"]["A"]["status"], "unconfirmed")
        del self.runs[3]["summary"]["shapes"]["B"]
        d = assess_individually(self.runs, "AB")
        self.assertEqual(d["shapes"]["A"]["status"], "gain")
        self.assertEqual(d["shapes"]["B"]["status"], "unconfirmed")
        self.assertIsNone(d["legacy"])
        for items in (list(reversed(self.runs)), self.runs[:1] + self.runs[:4]):
            with self.assertRaises(ValueError):
                assess_individually(items, "AC")
        self.runs[1]["report"] = self.runs[0]["report"]
        with self.assertRaisesRegex(ValueError, "reused"):
            assess_individually(self.runs, "A")

    def test_strict_both_sides_and_all_windows(self):
        for i in range(5):
            for side in ("reference", "candidate"):
                runs = copy.deepcopy(self.runs)
                runs[i]["summary"]["shapes"]["A"][side]["relative_iqr"] = .0401
                self.assertEqual(assess_individually(runs, "A")["shapes"]["A"]["status"], "unstable")
        for v, status in ((float("inf"), "unconfirmed"), (float("nan"), "unconfirmed"),
                          (1.0, "unstable"), (1.03, "gain")):
            self.runs[3]["summary"]["shapes"]["A"]["speedup"] = v
            self.assertEqual(assess_individually(self.runs, "A")["shapes"]["A"]["status"], status)

    def test_all_flat_and_ordered_subset(self):
        self.assertEqual(assess_individually(self.runs, ["D"])["shapes"]["D"]["status"], "flat")
        rows = [{"shape_id": k} for k in "ABCD"]
        self.assertEqual(select_source_shapes(rows, ["D", "A"]), [rows[0], rows[-1]])
        for bad in ([], ["A", "A"], ["A", "N"]):
            with self.assertRaises(ValueError):
                select_source_shapes(rows, bad)
