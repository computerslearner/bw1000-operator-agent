import unittest

from agent.source_shape_check import cases_for, validate_rows


class IndependentSourceShapes(unittest.TestCase):
    def setUp(self):
        freeze = {"tasks":{"matrix":{"shapes":[[2, 3, 5]]}}, "patterns":["uniform", "zeros", "tail_probe"],
                  "seeds":[11, 17], "timing_seed":11}
        self.cases = cases_for("matrix", freeze)
        self.hashes = {c["id"]:str(i) for i, c in enumerate(self.cases)}
        self.rows = []
        for case in self.cases:
            row = {"id":case["id"], "shape":case["shape"], "input_sha256":self.hashes[case["id"]],
                   "check":{"status":"provisional_pass"}}
            if case["lifecycle"]:
                row["lifecycle"] = {"status":"provisional_pass"}
            self.rows.append(row)

    def test_rejects_missing_duplicate_or_misbound_inputs(self):
        self.assertTrue(validate_rows(self.rows[::-1], self.cases, self.hashes))
        for rows in (self.rows[1:], self.rows[:-1] + self.rows[:1],
                     [dict(self.rows[0], input_sha256="different"), *self.rows[1:]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_rows(rows, self.cases, self.hashes)

    def test_lifecycle_and_final_row_numerics_are_required(self):
        self.rows[-1]["check"]["status"] = "numeric_fail"
        self.assertFalse(validate_rows(self.rows, self.cases, self.hashes))
        self.rows[0].pop("lifecycle")
        with self.assertRaisesRegex(ValueError, "lifecycle"):
            validate_rows(self.rows, self.cases, self.hashes)
