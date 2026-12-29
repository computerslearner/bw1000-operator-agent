import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_qwen_reduction import (
    MODEL, SCHEMA, URL, agent, parse_choice, select_strategy,
)


class PolicyTests(unittest.TestCase):
    def test_only_fixed_repairs(self):
        self.assertEqual(agent.validate_xgrammar_schema(SCHEMA), [])
        for k in ("wave_pair", "shared_tree", "abstain"):
            self.assertEqual(parse_choice({"choice": k}), k)
        for bad in (None, 1, {}, {"choice": "other"}, {"choice": "wave_pair", "source": "extra"}):
            with self.assertRaises(ValueError):
                parse_choice(bad)

    def simulate(self, value):
        sent = []

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self):
                return json.dumps(value).encode()

        def intercept(req, timeout):
            sent.append(json.loads(req.data))
            self.assertEqual(req.full_url, URL + "/chat/completions")
            self.assertEqual(timeout, 180)
            if value is None:
                raise TimeoutError("timed out")
            return Reply()

        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=intercept):
            result = select_strategy(Path(tmp), {"wave": 1e-5, "local": 0})
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["model"], MODEL)
            self.assertNotIn("H01", str(sent))
            return result

    def test_no_retry_after_timeout(self):
        res = self.simulate(None)
        self.assertEqual(res["status"], "timeout")
        self.assertIsNone(res["choice"])
        self.assertIsNone(res["completion_tokens"])

    def test_response_binding(self):
        answer = {"model": MODEL, "choices": [{"finish_reason": "stop",
                  "message": {"content": '{"choice": "wave_pair"}'}}]}
        self.assertEqual(self.simulate(answer)["choice"], "wave_pair")
        self.assertIsNone(self.simulate({**answer, "model": "wrong"})["choice"])
        answer["choices"][0]["finish_reason"] = "length"
        self.assertIsNone(self.simulate(answer)["choice"])
