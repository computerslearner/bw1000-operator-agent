import tempfile
import unittest
from pathlib import Path

from agent.source_workflow import proposal_patch
from optimization.jobs import device_slot, run_stage


class SourceWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.code = {"kernel.py": b"def build(n):\n    return n\n"}
        self.proposal = {"action": "patch", "reason": "test", "hypothesis": "test",
                         "expected_observation": "test", "falsification": "test",
                         "evidence_ids": ["case"], "edits": [{"path": "kernel.py",
                         "before": "    return n\n", "after": "    return n + 1\n"}]}

    def test_model_edit_must_bind_to_known_fact_and_exact_source(self):
        self.assertIn(b"+    return n + 1\n", proposal_patch(self.proposal, self.code, {"case"}, allow_patch=True))
        for facts, allow in [({"other"}, True), ({"case"}, False)]:
            with self.assertRaises(ValueError):
                proposal_patch(self.proposal, self.code, facts, allow_patch=allow)
        with self.assertRaisesRegex(ValueError, "unique"):
            proposal_patch(self.proposal, {"kernel.py": self.code["kernel.py"] * 2},
                           {"case"}, allow_patch=True)

    def test_job_resumes_once_and_reuses_completed_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            report.write_text('{"status":"complete"}')
            invoked = []
            def invoke(folder, *args):
                invoked.append(folder.name)
                if len(invoked) == 1:
                    raise KeyboardInterrupt
                return report, {"status":"complete"}
            with self.assertRaises(KeyboardInterrupt):
                run_stage(root, "eval", ["verified"], invoke)
            self.assertEqual(run_stage(root, "eval", ["verified"], invoke)[1]["status"], "complete")
            self.assertEqual(run_stage(root, "eval", ["verified"], invoke)[1]["status"], "complete")
            self.assertEqual(invoked, ["eval-1", "eval-2"])
            report.write_text('{"status":"modified"}')
            with self.assertRaisesRegex(ValueError, "changed"):
                run_stage(root, "eval", ["verified"], invoke)

    def test_device_slot_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock"
            with device_slot(path):
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    with device_slot(path):
                        self.fail("a second job entered")
