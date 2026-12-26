import unittest

from optimization.cost_model import (build_cost_context, milestone_reward,
                                     rank_strategies)


class CostModelTests(unittest.TestCase):
    def test_milestones_prioritize_correctness_then_stable_gain(self):
        self.assertEqual(milestone_reward(correctness="numeric_fail", compile_status="passed", speedup=3.0), -1)
        self.assertEqual(milestone_reward(correctness="provisional_pass", compile_status="passed", speedup=1.02), 0)
        self.assertEqual(milestone_reward(correctness="provisional_pass", compile_status="passed", speedup=1.10), 2)
        self.assertEqual(milestone_reward(correctness="provisional_pass", compile_status="passed", speedup=1.6), 3)
        self.assertEqual(milestone_reward(correctness="provisional_pass", compile_status="passed",
                                          speedup=1.6, worst_time_regression=0.08), -1)

    def test_unseen_strategy_gets_exploration_priority(self):
        space = {"strategies": [{"id": "a"}, {"id": "b"}]}
        ranked = rank_strategies(space, [{"strategy_id": "a", "reward": -1}])
        self.assertEqual(ranked[0]["strategy_id"], "b")

    def test_context_is_compact_and_keeps_history(self):
        space = {"strategies": [{"id": "a"}, {"id": "b"}]}
        context = build_cost_context(space, [{
            "candidate_id": "c", "strategy_id": "a",
            "visible": {"compile": "passed", "correctness": "provisional_pass",
                        "paired_timing": {"geomean_speedup": 1.2}},
        }])
        self.assertEqual(context["version"], "strategy-cost-model-v1")
        self.assertEqual(context["observations"][0]["reward"], 2)

    def test_history_strategy_id_is_preserved_for_next_round(self):
        space = {"strategies": [{"id": "a"}, {"id": "b"}]}
        context = build_cost_context(space, [{
            "candidate_id": "c", "strategy_id": "a",
            "visible": {"compile": "passed", "correctness": "provisional_pass",
                        "paired_timing": {"geomean_speedup": 1.2}},
        }])
        self.assertEqual(context["observations"][0]["strategy_id"], "a")
        self.assertEqual(context["ranking"][0]["strategy_id"], "a")

