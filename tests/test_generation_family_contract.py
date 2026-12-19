import unittest

from agent.generation_family_contract import (
    choose_winner,
    validate_family_source,
)


class MatmulFamilyContractTests(unittest.TestCase):
    def test_scalar_and_mmac_require_different_algorithm_markers(self):
        scalar = """
for k in T.serial(K):
    acc = acc + T.Cast("float32", A[row, k]) * T.Cast("float32", B[k, col])
"""
        mmac = """
acc = T.alloc_fragment((16, 16), "float32")
for k0 in T.serial(0, K, BK):
    T.gemm(a_frag, b_frag, acc)
"""
        self.assertEqual(validate_family_source(scalar, "scalar_fma"), [])
        self.assertEqual(validate_family_source(mmac, "mmac_fragment"), [])
        self.assertTrue(validate_family_source(mmac, "scalar_fma"))
        self.assertTrue(validate_family_source(scalar, "mmac_fragment"))

    def test_family_contract_reports_missing_marker_without_execution(self):
        rows = validate_family_source("for k in T.serial(K):\n    pass\n", "mmac_fragment")
        self.assertEqual(rows[0]["kind"], "missing_required_marker")

    def test_winner_requires_valid_candidates_and_uses_stable_score(self):
        candidates = [
            {"id": "scalar", "family": "scalar_fma", "valid": True,
             "stable_speedups": {"S": 1.1, "L": 1.3}},
            {"id": "mmac", "family": "mmac_fragment", "valid": True,
             "stable_speedups": {"S": 1.2, "L": 1.8}},
            {"id": "broken", "family": "scalar_fma", "valid": False,
             "stable_speedups": {"S": 9.0, "L": 9.0}},
        ]
        result = choose_winner(candidates, ("S", "L"))
        self.assertEqual(result["winner_id"], "mmac")
        self.assertEqual(result["status"], "selected")

    def test_winner_stays_unresolved_when_no_candidate_passes(self):
        result = choose_winner([{"id": "x", "valid": False}], ("S",))
        self.assertEqual(result["status"], "no_qualified_candidate")
        self.assertIsNone(result["winner_id"])
