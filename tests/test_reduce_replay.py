import unittest

from agent.reduce_replay import LAYOUTS, payload, score


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.table = {
            name: dict(code="hidden:"+name, status="gain" if name == "half" else "flat",
                       speedup=1.1 if name == "half" else 1., vgpr=42, lds=256)
            for name in LAYOUTS
        }
        self.study = dict(table=self.table, hardware=dict(lds=512, vgpr=35),
                          targets={"L04": dict(shape=[2048, 8192], kernel_us=28, wall_us=29)})

    def test_equal_space_and_visibility(self):
        blind, wall, hard = [payload(self.study, arm, ["mirror"])
                             for arm in ("model_blind", "model_wall", "model_hardware")]
        self.assertEqual(blind["available"], hard["available"])
        self.assertEqual(wall["available"], hard["available"])
        self.assertEqual(set(wall["available"]), {"half", "fold"})
        self.assertNotIn("hidden", str(hard))
        self.assertNotIn("gain", str(hard))
        self.assertEqual(blind["history"], [])
        self.assertEqual(set(blind["targets"]["L04"]), {"shape"})
        self.assertEqual(set(wall["targets"]["L04"]), {"shape", "wall_us"})
        self.assertNotIn("vgpr", wall["history"][0])
        self.assertEqual(hard["history"][0]["vgpr"], 42)
        self.assertEqual(hard["targets"]["L04"]["vgpr"], 35)

    def test_only_stable_gain_earns_credit(self):
        self.table["mirror"].update(status="unstable", speedup=10.)
        self.assertEqual(score(self.table, ["mirror", "half"])["first_gain"], 2)
        self.assertEqual(score(self.table, ["fold", "mirror"])["speedup"], 1.)
        self.assertIsNone(score(self.table, [])["code"])
        for invalid in (["mirror", "mirror"], ["bogus"], list(LAYOUTS)):
            with self.assertRaises(ValueError):
                score(self.table, invalid)
