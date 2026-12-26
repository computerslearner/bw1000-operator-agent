import unittest

from agent.v2_suite import final_rows, screen


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"shape-{i}" for i in range(10)]
        self.runs = []
        for i, label in enumerate(("control-1", "control-2", "screen", "confirm-1", "confirm-2")):
            shapes = {k: dict(speedup=1., reference=dict(relative_iqr=.01),
                              candidate=dict(relative_iqr=.01)) for k in self.ids}
            if i > 1:
                shapes[self.ids[0]]["speedup"] = 1.6
            self.runs.append(dict(label=label, report=dict(sha256=str(i)), summary=dict(shapes=shapes)))

    def checks(self):
        def side(value):
            return dict(wall_group_mean_us=dict(samples_us=[value]*15))
        return [dict(timing=dict(shapes=[dict(shape_id=k, reference=side(2.), candidate=side(1.),
                                              wall_speedup=2.) for k in self.ids])) for _ in range(3)]

    def test_small_gain_and_full_target_are_distinct(self):
        result = screen(self.runs, self.ids)
        self.assertTrue(result["usable"])
        self.assertEqual(result["gains"], 1)
        rows = final_rows(self.checks(), self.ids, result["decision"])
        self.assertEqual(sum(r["meets_both"] for r in rows.values()), 1)
        self.assertIsNone(final_rows(self.checks(), self.ids, None)[self.ids[0]]["g0"])
        for run in self.runs[2:]:
            run["summary"]["shapes"][self.ids[0]]["speedup"] = 1.1
        weak = screen(self.runs, self.ids)
        self.assertTrue(weak["usable"])
        self.assertFalse(final_rows(self.checks(), self.ids, weak["decision"])[self.ids[0]]["meets_both"])

    def test_instability_or_loss_blocks_whole_candidate(self):
        for run in self.runs[2:]:
            run["summary"]["shapes"][self.ids[1]]["speedup"] = .8
            self.assertFalse(screen(self.runs, self.ids)["usable"])

    def test_no_missing_shapes_or_noisy_wins(self):
        checks = self.checks()
        checks[-1]["timing"]["shapes"][0]["candidate"]["wall_group_mean_us"]["samples_us"][:6] = [.1]*6
        result = screen(self.runs, self.ids)
        self.assertFalse(final_rows(checks, self.ids, result["decision"])[self.ids[0]]["meets_both"])
        checks[1]["timing"]["shapes"].pop()
        with self.assertRaises(ValueError):
            final_rows(checks, self.ids, None)
