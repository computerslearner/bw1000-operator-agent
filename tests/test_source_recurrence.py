import unittest

from agent.source_recurrence import focus, select_graphs


def observation(seed, graph="a", conditions="p", regression=True):
    return {"seed": seed, "graph": graph, "conditions": conditions, "calls": [],
            "reference_us": 4.7, "candidate_us": 5.3, "screen": str(seed),
            "regression": regression}


class RecurrenceTests(unittest.TestCase):
    def test_requires_independent_seeds_under_matching_conditions(self):
        rows = [observation(1), observation(1), observation(2, conditions="q")]
        self.assertEqual(select_graphs(rows), [])

    def test_mixed_outcomes_do_not_become_negative_feedback(self):
        self.assertEqual(select_graphs([observation(1), observation(2),
                                        observation(3, regression=False)]), [])

    def test_distinguishes_same_launch_with_different_device_code(self):
        rows = [observation(1), observation(2), observation(3, graph="b")]
        ranked = select_graphs(rows)
        self.assertEqual([r["graph"] for r in ranked], ["a"])
        self.assertIn("2/3", focus({"ranked": ranked, "campaigns": 3}))
        self.assertEqual(focus({"ranked": [], "campaigns": 3}), "")
