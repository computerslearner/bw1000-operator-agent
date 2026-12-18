import unittest

from agent.model_endpoint_diagnostics import classify_historical_request, diagnostics, endpoint_descriptor


class ModelEndpointDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {
                "base_url": "http://generation.example/v1",
                "name": "Qwen3.8-Flash-Next",
                "version": "frozen-v1",
                "timeout_seconds": 900,
                "health_base_url": "http://health.example/v1",
            }
        }

    def test_nested_config_and_separate_roles_are_described_without_secrets(self):
        health = endpoint_descriptor(self.config, "health")
        generation = endpoint_descriptor(self.config, "generation")
        self.assertEqual(health["endpoint_role"], "health")
        self.assertEqual(health["endpoint_url"], "http://health.example/v1/chat/completions")
        self.assertEqual(generation["endpoint_url"], "http://generation.example/v1/chat/completions")
        self.assertNotIn("api_key", str(health).lower())
        self.assertEqual(len(health["config_sha256"]), 64)

    def test_historical_http_500_is_service_failure_and_retains_null_response(self):
        record = classify_historical_request({
            "status": "model_result_unknown", "error_type": "HTTPError",
            "http_status": 500, "request_sha256": "a" * 64,
            "response_sha256": None, "seconds": 0.2,
        })
        self.assertEqual(record["failure_class"], "model_service_failure")
        self.assertIsNone(record["response_sha256"])

    def test_diagnostics_is_read_only_and_fail_closed_when_history_failed(self):
        result = diagnostics(self.config, {
            "layernorm": {"status": "model_result_unknown", "error_type": "HTTPError", "http_status": 500},
            "matmul": {"status": "model_result_unknown", "error_type": "HTTPError", "http_status": 500},
        })
        self.assertFalse(result["network_called"])
        self.assertFalse(result["endpoint_available"])
        self.assertFalse(result["formal_repair_allowed"])
        self.assertEqual(result["diagnosis"]["generation_service_failures"], 2)
        self.assertEqual(result["diagnosis"]["cause_assessment"]["wrong_endpoint"], "ruled_out_by_config_match")
        self.assertIn("unknown", result["diagnosis"]["cause_assessment"]["proxy_layer"])


if __name__ == "__main__":
    unittest.main()
