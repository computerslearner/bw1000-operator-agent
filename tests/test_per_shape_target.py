import unittest

from agent.source_scoring import per_shape_target


class PerShapeTargetTests(unittest.TestCase):
    def test_target_requires_every_shape(self):
        row = {"shapes": {"D01": {"speedup": 1.6}, "D02": {"speedup": 1.4}}}
        result = per_shape_target(row, 1.5, ["D01", "D02"])
        self.assertFalse(result["all_shapes_qualified"])
        self.assertEqual(result["shapes"]["D01"]["status"], "qualified")
        self.assertEqual(result["shapes"]["D02"]["status"], "infeasible")

    def test_no_target_keeps_legacy_gate(self):
        result = per_shape_target({"shapes": {"D01": {"speedup": 0.4}}}, None)
        self.assertFalse(result["enabled"])
        self.assertTrue(result["all_shapes_qualified"])


if __name__ == "__main__":
    unittest.main()
