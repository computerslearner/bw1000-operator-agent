import io
import json
import unittest
from unittest.mock import patch

from agent.model import ModelClient


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.client = ModelClient({"base_url": "http://localhost:8003/v1",
                                   "name": "Qwen3.8-Flash-Next",
                                   "max_tokens": 1024, "temperature": 0.7,
                                   "timeout_seconds": 10})

    @patch("agent.model.urllib.request.urlopen")
    def test_deployed_profiles_enable_thinking_for_both_clients(self, urlopen):
        from agent.advisor import Advisor
        from agent.generation import CONFIG
        from runner.contract import ROOT
        for path in (CONFIG, ROOT / "configs/agent_add_relu_thinking.json"):
            cfg = json.loads(path.read_bytes())["model"]
            self.assertIs(Advisor(cfg).request_data({})["chat_template_kwargs"]["enable_thinking"], True)
            urlopen.return_value = self.answer()
            ModelClient(cfg).choose([], [])
            self.assertIs(json.loads(urlopen.call_args.args[0].data)["chat_template_kwargs"]["enable_thinking"], True)

    def answer(self, *, model="Qwen3.8-Flash-Next", content=None):
        return io.BytesIO(json.dumps({"model": model,
            "choices": [{"message": {"content": content or json.dumps(
                {"candidate_id": "block512", "reason": "try registered block size"})}}],
            "usage": {"total_tokens": 15}}).encode())

    @patch("agent.model.urllib.request.urlopen")
    def test_request_uses_registered_candidates_and_feedback(self, urlopen):
        urlopen.return_value = self.answer()
        selected, metadata = self.client.choose(
            [{"id": "block512", "plan": {"block": 512, "threads": 128}}],
            [{"candidate_id": "baseline", "status": "passed", "score": 1.0,
              "metric_us": 10, "timing": {"status": "passed"},
              "report": "/private/path/report.json"}])
        request = urlopen.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:8003/v1/chat/completions")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(body["stream"])
        self.assertEqual(body["model"], "Qwen3.8-Flash-Next")
        self.assertNotIn("/private/path", body["messages"][1]["content"])
        self.assertEqual(selected, "block512")
        self.assertEqual(metadata["total_tokens"], 15)
        self.assertGreaterEqual(metadata["wall_seconds"], 0)

    @patch("agent.model.urllib.request.urlopen")
    def test_wrong_model_or_unstructured_response_is_rejected(self, urlopen):
        for response in (self.answer(model="other"), self.answer(content="run shell code")):
            urlopen.return_value = response
            with self.assertRaises(ValueError):
                self.client.choose([], [])


if __name__ == "__main__":
    unittest.main()
