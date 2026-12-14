import unittest

from analysis.reduce_diagnosis import metrics, hypothesis
from optimization.reduce_probe import summarize


class DiagnosticsTests(unittest.TestCase):
    def test_units_and_coverage(self):
        for value in ("1.2", "nan(%)", "101(%)", "3(bytes)"):
            with self.assertRaises(ValueError):
                metrics([{"size of L2 cache read": value}]*20, "pmc-read")
        with self.assertRaises(ValueError):
            metrics([], "pmc")
        self.assertEqual(metrics([{"size of L2 cache read":"3.1(kilobytes)"}]*20,
                                 "pmc-read")["l2_read_vendor_kb"], 3.1)

    def test_controls(self):
        log = "".join(f"PROBE {n} {m} {12 if m == 0 else 10}\n"
                      for n in (4096,8192) for m in range(4) for _ in range(9))
        with self.assertRaises(ValueError):
            summarize(log.split("\n",1)[1])
        rows = summarize(log)
        data = hypothesis({"l2_hit_pct":2},list(rows.values()))
        self.assertEqual(data["focus"], "try_vector_load")
        self.assertIsNone(data["dram_utilization"])
        rows["4096"]["wave"]["riqr"] = .11
        data = hypothesis({"l2_hit_pct":2},list(rows.values()))
        self.assertEqual(data["focus"], "unknown")
        self.assertIsNone(data["prompt"]["probe_scalar_over_vector"])
