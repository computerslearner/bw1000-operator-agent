import unittest

from runner.timing import benchmark_pair


class TimingTests(unittest.TestCase):
    def test_times_complete_calls_and_alternates_order(self):
        now = [0]
        counts = {"reference": 0, "candidate": 0}
        def ref():
            counts["reference"] += 1
            now[0] += 30_000
        def candidate():
            counts["candidate"] += 1
            now[0] += 20_000
        config = {"warmup": 1, "iterations_per_group": 2, "groups": 3,
                  "max_relative_iqr": .15}
        result = benchmark_pair(ref, candidate, synchronize=lambda: None,
                                config=config, clock_ns=lambda: now[0])
        self.assertEqual(counts, {"reference": 7, "candidate": 7})
        self.assertEqual(result["reference"]["samples_us"], [30., 30., 30.])
        self.assertEqual(result["candidate"]["samples_us"], [20., 20., 20.])
        self.assertEqual(result["speedup"], 1.5)
        self.assertEqual(result["orders"][1], ["candidate", "reference"])
        self.assertTrue(result["stable"])

    def test_rejects_nonpositive_measurement(self):
        config = {"warmup": 0, "iterations_per_group": 1, "groups": 3,
                  "max_relative_iqr": .15}
        with self.assertRaises(ValueError):
            benchmark_pair(lambda: None, lambda: None,
                           synchronize=lambda: None, config=config, clock_ns=lambda: 0)
