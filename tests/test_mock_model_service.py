import unittest

from agent.mock_model_service import run_all, run_fixture


class MockModelServiceTests(unittest.TestCase):
    def test_valid_layernorm_and_matmul_complete_synthetic_chain(self):
        for name in ("layernorm_valid", "matmul_valid"):
            result = run_fixture(name)
            self.assertEqual(result["status_final"], "synthetic_pass")
            self.assertTrue(result["synthetic_fixture"])
            self.assertEqual(result["model_requests"], 0)
            self.assertEqual(result["device_runs"], 0)
            self.assertTrue(result["candidate_entered_compile"])
            self.assertTrue(result["candidate_correctness"])
            self.assertTrue(result["candidate_pair"])
            self.assertFalse(result["performance_gate"]["passed"])
            self.assertFalse(result["performance_promoted"])

    def test_http_500_is_fail_closed_without_retry(self):
        result = run_fixture("http_500")
        self.assertEqual(result["failure_class"], "model_service_failure")
        self.assertEqual(result["model_requests"], 0)

    def test_bad_schema_and_rejections_fail_closed(self):
        self.assertEqual(run_fixture("bad_schema")["failure_class"], "generation_schema_failure")
        self.assertEqual(run_fixture("threads_only")["failure_class"], "model_rejected")
        self.assertEqual(run_fixture("semantic_change")["failure_class"], "model_rejected")
        self.assertEqual(run_fixture("duplicate_schedule")["failure_class"], "model_rejected")

    def test_fixture_records_hashes_and_health_generation_roles(self):
        result = run_fixture("layernorm_valid")
        self.assertEqual(len(result["request_sha256"]), 64)
        self.assertEqual(len(result["response_sha256"]), 64)
        self.assertTrue(result["health_schema_pass"])
        self.assertTrue(result["generation_schema_pass"])

        result = run_fixture("http_500")
        self.assertFalse(result["generation_schema_pass"])
        self.assertEqual(result["http_status"], 500)
        self.assertEqual(result["device_runs"], 0)

    def test_all_metrics_are_synthetic_only(self):
        result = run_all()
        self.assertTrue(result["synthetic_fixture"])
        self.assertEqual(result["model_requests"], 0)
        self.assertEqual(result["device_runs"], 0)
        self.assertFalse(result["formal_performance_eligible"])
        self.assertEqual(result["metrics"]["repair_candidate_compile_rate"], 2 / 7)


if __name__ == "__main__": unittest.main()
