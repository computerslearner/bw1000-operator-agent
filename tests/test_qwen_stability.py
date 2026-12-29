import unittest
from scripts.run_qwen_stability import decisions, historical_run


def windows():
    def row(speed):
        return {"speedup": speed, "candidate": {"relative_iqr": .02}, "reference": {"relative_iqr": .01}}
    return [{"label": name, "report": {"sha256": str(i)},
             "summary": {"shapes": {key: row(1.0 if i < 2 else 1.2) for key in "abc"}}}
            for i, name in enumerate(("control-1", "control-2", "screen", "confirm-1", "confirm-2"))]


class PairTests(unittest.TestCase):
    groups = {"a": ["a"], "bc": ["b", "c"]}

    def test_five_independent_reports_required(self):
        data = windows()
        self.assertTrue(decisions(data, self.groups)["whole_task_eligible"])
        data[-1]["report"] = data[-2]["report"]
        with self.assertRaises(ValueError):
            decisions(data, self.groups)

    def test_noise_blocks_only_affected_group_and_whole_bundle(self):
        for field in ("aa", "ab", "drift"):
            data = windows()
            if field == "drift":
                data[0]["summary"]["shapes"]["c"]["speedup"] = 1.05
            else:
                data[0 if field == "aa" else 3]["summary"]["shapes"]["b"]["candidate"]["relative_iqr"] = .05
            r = decisions(data, self.groups)
            self.assertTrue(r["regimes"]["a"]["recommend_history"])
            self.assertFalse(r["regimes"]["bc"]["recommend_history"])
            self.assertFalse(r["whole_task_eligible"])

    def test_no_cherry_picking_in_regime(self):
        data = windows()
        data[4]["summary"]["shapes"]["c"]["speedup"] = .85
        self.assertFalse(decisions(data, self.groups)["regimes"]["bc"]["recommend_history"])
        with self.assertRaises(ValueError):
            decisions(data, {"partial": ["a", "c"]})
        with self.assertRaises(ValueError):
            decisions(data, {"first": ["a", "c"], "other": ["c", "b"]})

    def test_exact_run_paths(self):
        self.assertEqual(historical_run("matmul_v1", "history")[1].name, "seed1-a2")
        self.assertEqual(historical_run("matmul_v1", "parent")[1].name, "seed2026-a1")
