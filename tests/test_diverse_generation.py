import unittest

from agent.diverse_generation import add_candidate, handoff, new_group, select_group_winner


class DiverseGenerationGroupTests(unittest.TestCase):
    def test_group_requires_two_distinct_families(self):
        with self.assertRaises(ValueError):
            new_group("matmul_v1", ["S", "L"], families=("scalar_fma", "scalar_fma"))

    def test_group_does_not_select_until_both_families_are_confirmed(self):
        group = new_group("matmul_v1", ["S", "L"])
        add_candidate(group, family="scalar_fma", candidate_id="s", phase="g0",
                      status="confirmed", valid=True, stable_speedups={"S": 1.1, "L": 1.2})
        result = select_group_winner(group)
        self.assertEqual(result["status"], "selection_unresolved")

    def test_group_selects_stable_winner_and_creates_inheritance_handoff(self):
        group = new_group("matmul_v1", ["S", "L"])
        add_candidate(group, family="scalar_fma", candidate_id="s", phase="g0",
                      status="confirmed", valid=True, stable_speedups={"S": 1.1, "L": 1.2},
                      evidence={"report": "rs"})
        add_candidate(group, family="mmac_fragment", candidate_id="m", phase="structural_probe",
                      status="confirmed", valid=True, stable_speedups={"S": 1.3, "L": 1.7},
                      parent_id="g0-m", evidence={"report": "rm"})
        result = select_group_winner(group)
        self.assertEqual(result["winner_id"], "m")
        self.assertEqual(handoff(group)["incumbent_family"], "mmac_fragment")

    def test_infrastructure_blocked_candidate_is_retained_without_becoming_valid(self):
        group = new_group("matmul_v1", ["S"])
        row = add_candidate(group, family="scalar_fma", candidate_id="blocked", phase="g0",
                            status="blocked", failure_class="infrastructure_blocked",
                            error="No such image")
        self.assertEqual(row["failure_class"], "infrastructure_blocked")
        self.assertIsNone(row["valid"])


if __name__ == "__main__":
    unittest.main()
