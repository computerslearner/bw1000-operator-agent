import copy
import unittest

from agent.generation_residual_rounding import EXPECTED, validate


class ResidualWitnessCoverage(unittest.TestCase):
    def setUp(self):
        self.shapes = [[8, 192], [13, 769]]
        self.rows = [{"shape": shape, "consumer": name, "observed": expected, "expected": expected,
                      "omitted": omitted, "different_elements": 0}
                     for shape in self.shapes for name, (expected, omitted) in EXPECTED.items()]

    def test_each_consumer_is_required_on_each_shape(self):
        self.assertTrue(validate(self.rows, self.shapes))
        for rows in (self.rows[:-1], self.rows[:-1] + [self.rows[0]]):
            with self.assertRaises(ValueError):
                validate(rows, self.shapes)

    def test_wrong_output_and_invalid_receipts(self):
        for name, (expected, omitted) in EXPECTED.items():
            rows = copy.deepcopy(self.rows)
            row = next(r for r in rows if r["consumer"] == name)
            row.update(observed=omitted, different_elements=1)
            self.assertFalse(validate(rows, self.shapes))
            row["different_elements"] = 0
            with self.assertRaises(ValueError):
                validate(rows, self.shapes)
            row.update(observed=expected, different_elements=999999)
            with self.assertRaises(ValueError):
                validate(rows, self.shapes)
