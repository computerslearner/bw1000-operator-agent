import json
import unittest

from agent.model_service_preflight import (
    error_summary, metrics, parse_response, request_body, request_identity,
    token_fields,
)


def response(model="Qwen3.8-Flash-Next", content=None, usage=None, finish="stop"):
    return json.dumps({"id": "health-1", "model": model,
        "choices": [{"message": {"content": json.dumps(content or {"ok": True, "service": "health"})},
                     "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                            "completion_tokens_details": {"reasoning_tokens": 0}}}).encode()


class ModelServicePreflightTests(unittest.TestCase):
    def test_request_is_minimal_and_hashed(self):
        body = request_body("Qwen3.8-Flash-Next")
        self.assertEqual(body["max_tokens"], 64)
        self.assertIn("structured_outputs", body)
        ident = request_identity(body)
        self.assertEqual(len(ident["request_sha256"]), 64)
        self.assertGreater(ident["request_bytes"], 0)

    def test_valid_response_schema_and_tokens(self):
        result = parse_response(response(), expected_model="Qwen3.8-Flash-Next")
        self.assertTrue(result["health"]["ok"])
        self.assertEqual(result["tokens"]["input_tokens"], 10)
        self.assertEqual(result["tokens"]["reasoning_tokens"], 0)

    def test_http_status_and_model_identity_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "HTTP status"):
            parse_response(b'{"error":"boom"}', expected_model="Qwen3.8-Flash-Next", http_status=500)
        with self.assertRaisesRegex(ValueError, "identity"):
            parse_response(response(model="other"), expected_model="Qwen3.8-Flash-Next")

    def test_bad_schema_and_missing_tokens_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            parse_response(response(content={"ok": False, "service": "health"}), expected_model="Qwen3.8-Flash-Next")
        with self.assertRaisesRegex(ValueError, "token"):
            parse_response(response(usage={"prompt_tokens": 1}), expected_model="Qwen3.8-Flash-Next")

    def test_error_summary_is_bounded(self):
        self.assertLessEqual(len(error_summary(None, b"x" * 1000)), 500)
        self.assertIn("HTTP", error_summary(RuntimeError("HTTP 500")))

    def test_metrics_failures_and_health_rates(self):
        value = metrics([
            {"health_pass": True, "response_schema_pass": True, "input_tokens": 10,
             "output_tokens": 3, "reasoning_tokens": 1, "service_seconds": .2},
            {"health_pass": False, "response_schema_pass": False,
             "failure_class": "model_service_failure", "service_seconds": .1},
        ])
        self.assertEqual(value["model_health_pass_rate"], .5)
        self.assertEqual(value["response_schema_pass_rate"], .5)
        self.assertEqual(value["model_service_failure_rate"], .5)
        self.assertEqual(value["model_request_cost"]["requests"], 2)


if __name__ == "__main__":
    unittest.main()
