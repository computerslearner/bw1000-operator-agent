import unittest

from agent.model_endpoint_diagnostics import (classify_historical_request, diagnostics,
                                               endpoint_descriptor, generation_recovery_gate)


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

    def test_diagnostic_receipt_fields_keep_headers_and_body_hashes_separate(self):
        record = classify_historical_request({
            "status": "model_result_unknown", "error_type": "HTTPError", "http_status": 500,
            "request_sha256": "a" * 64, "response_sha256": None, "raw_response_sha256": None,
            "error_body_sha256": "b" * 64, "request_time": 123.0,
            "response_headers_summary": {"content_type": "application/json"},
        })
        self.assertEqual(record["error_body_sha256"], "b" * 64)
        self.assertIsNone(record["raw_response_sha256"])
        self.assertEqual(record["response_headers_summary"]["content_type"], "application/json")

    def test_diagnostics_is_read_only_and_fail_closed_when_history_failed(self):
        result = diagnostics(self.config, {
            "layernorm": {"status": "model_result_unknown", "error_type": "HTTPError", "http_status": 500},
            "matmul": {"status": "model_result_unknown", "error_type": "HTTPError", "http_status": 500},
        })
        self.assertFalse(result["network_called"])
        self.assertFalse(result["endpoint_available"])
        self.assertFalse(result["formal_repair_allowed"])
        self.assertEqual(result["diagnosis"]["generation_service_failures"], 2)
        self.assertEqual(result["diagnosis"]["cause_assessment"]["wrong_endpoint"], "possible")
        self.assertIn("unknown", result["diagnosis"]["cause_assessment"]["proxy_layer"])

    def test_health_200_never_implies_generation_available(self):
        health = {"schema_version": "health_response_v1", "model_health_pass": True}
        self.assertFalse(generation_recovery_gate(health=health, generation=None)["real_repair_allowed"])
        generation = {"schema_version": "generation_response_v1", "status": "parsed",
                      "request_sha256": "a" * 64, "response_sha256": "b" * 64,
                      "model": "Qwen3.8-Flash-Next", "usage": {"input_tokens": 1},
                      "proposal_sha256": "c" * 64}
        self.assertTrue(generation_recovery_gate(health=health, generation=generation)["real_repair_allowed"])


if __name__ == "__main__":
    unittest.main()
