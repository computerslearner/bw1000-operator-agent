import json
import unittest

from agent.generation import CONTRACT_CONFIG, INDEPENDENT_TASKS, generation_advisor
from agent.first_draft import GUIDES


class FirstDraftTests(unittest.TestCase):
    def test_wire_and_repair_context(self):
        cfg = json.loads(CONTRACT_CONFIG.read_text())["model"]
        a = generation_advisor(cfg)
        b = generation_advisor({**cfg, "generation_first_draft": "simple_v1"})
        self.assertEqual(set(GUIDES), set(INDEPENDENT_TASKS))
        for task in INDEPENDENT_TASKS:
            payload = {"task": {"task_key": task}}
            control = a.request_data(payload)
            treatment = b.request_data(payload)
            body = json.loads(treatment["messages"][-1]["content"])
            self.assertTrue(body.pop("first_draft_guidance"))
            self.assertEqual(body, payload)
            treatment["messages"][-1]["content"] = control["messages"][-1]["content"]
            self.assertEqual(treatment, control)
            repair = {**payload, "previous_result": {"error": "compile failed"}}
            self.assertEqual(a.request_data(repair), b.request_data(repair))
