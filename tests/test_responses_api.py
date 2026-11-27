import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.advisor import Advisor
from agent import responses_api, source_campaign
from agent.source_rounds import reported_usage


class ResponsesTests(unittest.TestCase):
    def test_completed_response_and_campaign_replay_counts(self):
        config = {"api": "responses", "name": "gpt-6.2-astra", "reasoning_effort": "high",
                  "max_tokens": 4096, "timeout_seconds": 30}
        data = {"object": "response", "status": "completed", "model": config["name"],
                "output": [{"type": "reasoning"}, {"type": "message", "content": [
                    {"type": "output_text", "text": '{"action":"stop"}'}]}],
                "usage": {"input_tokens": 42, "output_tokens": 99, "total_tokens": 141,
                          "output_tokens_details": {"reasoning_tokens": 77}}}
        advisor = Advisor(config, response_schema={"anyOf": []})
        body = advisor.request_data({"task": "op01"})
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertFalse(body["store"])
        self.assertNotIn("temperature", body)
        with tempfile.TemporaryDirectory() as tmp, patch.object(responses_api, "dispatch", return_value=json.dumps(data).encode()):
            decision, counts = advisor.propose({}, tmp, 10)
            self.assertEqual(decision["action"], "stop")
            self.assertEqual(counts["reasoning_tokens"], 77)
            self.assertEqual(reported_usage(Path(tmp) / "response.json")["total_tokens"], 141)
        for state, parts in [("incomplete", []), ("completed", [{"type": "message",
                                  "content": [{"type": "refusal"}]}])]:
            with self.assertRaises(ValueError):
                responses_api.parse({**data, "status": state, "output": parts})

    def test_campaign_cli_accepts_profile_and_profile_budget(self):
        with patch("sys.argv", ["campaign", "start", "pilot", "--baseline", "base",
                   "--profile", "trace", "--profile-budget", "0"]), patch.object(source_campaign, "start") as start, \
                patch.object(source_campaign, "resume"), patch.object(source_campaign, "summary", return_value={}):
            source_campaign.main()
            self.assertEqual(start.call_args.kwargs["profile"], "trace")
            self.assertEqual(start.call_args.kwargs["limits"]["profile"], 0)
