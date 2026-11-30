import unittest
from analysis.workload_lifecycle import lifetime_view,decision_context

class WorkloadLifecycleTests(unittest.TestCase):
    def test_only_lifetime_information_changes_between_groups(self):
        candidates=[{"id":"a","plan":{"strategy":"retain","threads":128},"source_sha256":"x"}]
        contexts=[decision_context("residual_rmsnorm_v1",[1,3584],candidates,[],{"id":"parent","wall_us":20},{"sha256":"profile"},mode) for mode in ("none","logical","layered")]
        common=[{k:v for k,v in c.items() if k!="lifetime_info"} for c in contexts]
        self.assertEqual(common[0],common[1]);self.assertEqual(common[1],common[2])
        self.assertEqual(contexts[0]["lifetime_info"],None)
    def test_unobserved_timings_and_confirmations_cannot_enter_candidate_metadata(self):
        for leak in ("wall_us","latencies_us","confirmation","oracle","independent_confirmation"):
            with self.assertRaises(ValueError):
                decision_context("residual_rmsnorm_v1",[1,3584],[{"id":"a","plan":{"strategy":"retain","threads":128},leak:1}],[],{},None,"none")
        with self.assertRaises(ValueError):
            decision_context("residual_rmsnorm_v1",[1,3584],[{"id":"a","plan":{"strategy":"retain","threads":128}}],[{"candidate_id":"hidden","status":"passed"}],{},None,"none")
    def test_storage_units_and_output_order_are_explicit(self):
        early=lifetime_view("matmul_bias_silu_v1",[128,18944,3584],{"strategy":"early","threads":128},"layered")
        late=lifetime_view("matmul_bias_silu_v1",[128,18944,3584],{"strategy":"late","threads":128},"layered")
        self.assertEqual(early["invocation_peak_bytes"]-late["invocation_peak_bytes"],128*18944*2)
        self.assertIsNone(early["measured_occupancy"])
        norm=lifetime_view("residual_rmsnorm_v1",[1,3584],{"strategy":"retain","threads":128},"logical")
        self.assertIn("block_logical_peak_bytes",norm)
        self.assertNotIn("physical_registers",norm)
