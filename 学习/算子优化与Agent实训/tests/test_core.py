import math
import unittest
from operator_bench.search import best_report, search


class SearchTests(unittest.TestCase):
    def test_wrong_fast_candidate_cannot_replace_correct_one(self):
        reports = [dict(status='ok', correct=True, latency_ms=3),
                   dict(status='wrong', correct=False, latency_ms=0.01),
                   dict(status='ok', correct=True, latency_ms=5)]
        self.assertEqual(best_report(reports)['latency_ms'], 3)

    def test_failures_consume_budget(self):
        def evaluate(x):
            if x == 0:
                raise RuntimeError('compile error')
            return dict(status='ok', correct=True, latency_ms=float(x))
        reports = search([0, 3, 1], evaluate, budget=2)
        self.assertEqual(len(reports), 2)
        self.assertEqual(best_report(reports)['latency_ms'], 3)
        self.assertEqual(reports[0]['status'], 'error')

    def test_invalid_latency_is_never_best(self):
        for value in [0, -1, math.nan, math.inf, True]:
            self.assertIsNone(best_report([dict(status='ok', correct=True, latency_ms=value)]))

    def test_zero_budget_is_rejected(self):
        for value in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                search([], lambda _: {}, budget=value)


if __name__ == '__main__':
    unittest.main()
