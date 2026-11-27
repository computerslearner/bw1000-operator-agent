import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.source_rounds import prepare, history_context
from runner.observation import digest


class RoundTests(unittest.TestCase):
    def test_history_visibility(self):
        evaluation = {"compile":{"status":"passed"}, "correctness":{"status":"provisional_pass"}}
        for mode in ("F0","F1","F2","F3"):
            history, ids = history_context(mode, "child", evaluation, {"shapes":{"R07":{"speedup":0.958}}})
            self.assertEqual("paired_timing" in history, mode != "F0")
            self.assertEqual("round:1:paired_timing" in ids, mode != "F0")
            self.assertIn("round:1:correctness", ids)

    def test_resume_repairs_unpublished_request_and_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = "a"*32
            source = root / "validation.json"
            source.write_text("{}")
            request = {"messages":[{"role":"user","content":"test"}]}
            def build(session):
                return {"session_id":session,"sources":{str(source):digest(source)}}, request
            with patch("agent.source_rounds.TASKS", root/"tasks"), patch("agent.source_rounds.build_round", side_effect=build):
                record, folder = prepare(seed)
                self.assertEqual(json.loads((folder/"request.json").read_bytes()),request)
                self.assertEqual(prepare(seed)[0],record)
                (folder/"request.json").unlink()
                self.assertEqual(prepare(seed)[0],record)
                source.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, "changed"):
                    prepare(seed)
