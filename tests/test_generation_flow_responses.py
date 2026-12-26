import unittest

from agent.generation_flow import _payload_from_prepared


class PreparedRequestTransportTests(unittest.TestCase):
    def test_chat_completions_payload(self):
        self.assertEqual(
            _payload_from_prepared({"messages": [{"role": "user", "content": '{"task": "add"}'}]}),
            {"task": "add"},
        )

    def test_responses_payload(self):
        self.assertEqual(
            _payload_from_prepared({"input": '{"task": "reduce"}'}),
            {"task": "reduce"},
        )

    def test_responses_json_only_prefix(self):
        self.assertEqual(
            _payload_from_prepared({"input": 'Return JSON only.\n{"task": "softmax"}'}),
            {"task": "softmax"},
        )


if __name__ == "__main__":
    unittest.main()
