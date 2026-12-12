import json
import unittest

from agent.generation import CONTRACT_CONFIG, INDEPENDENT_TASKS, generation_advisor
from agent.first_draft import GUIDES


class FirstDraftTests(unittest.TestCase):
    def test_public_semantics_are_additive_and_first_response_only(self):
        from agent.first_draft import OBSERVED_FAILURES, SEMANTICS
        cfg = json.loads(CONTRACT_CONFIG.read_bytes())["model"]
        self.assertEqual(set(SEMANTICS), set(INDEPENDENT_TASKS))
        control = generation_advisor({**cfg, "generation_first_draft": "simple_v1"})
        trial = generation_advisor({**control.config, "generation_semantic_guidance": "public_v1"})
        for task in INDEPENDENT_TASKS:
            payload = {"task": {"task_key": task}}
            original = json.loads(control.request_data(payload)["messages"][-1]["content"])
            guided = json.loads(trial.request_data(payload)["messages"][-1]["content"])
            note = guided.pop("generation_semantics")
            self.assertEqual(guided, original)
            self.assertEqual(note["semantics"], SEMANTICS[task])
            self.assertEqual("public_failure" in note, task in OBSERVED_FAILURES)
            repair = {**payload, "previous_result": {"error": "compile failed"}}
            self.assertEqual(control.request_data(repair), trial.request_data(repair))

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
