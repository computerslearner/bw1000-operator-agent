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


    def test_fusion_lifetimes_account_for_overlapping_temporary_buffers(self):
        from analysis.fusion_liveness import features
        shape = (127,255,129)
        separate = features("matmul_bias_silu_v1", shape, "separate", tile=(16,16,16), threads=128)
        full = features("matmul_bias_silu_v1", shape, "full", tile=(16,16,16), threads=128)
        self.assertEqual(separate["peak_bytes"]["global_temporary"], 4 * shape[0] * shape[1])
        self.assertEqual(separate["kernel_launches"], 3)
        self.assertNotIn("global_temporary", full["peak_bytes"])

    def test_search_space_has_distinct_plans_and_covers_budgeted_fusion(self):
        from optimization.fusion_search import configurations
        plans = list(configurations("matmul_bias_silu_v1"))
        self.assertGreaterEqual(len(plans), 64)
        self.assertEqual(len({(p["strategy"], tuple(p["tile"]), p["threads"]) for p in plans}), len(plans))


    def test_feedback_levels_do_not_expose_unselected_observations(self):
        import hashlib
        import json
        from types import SimpleNamespace
        from agent.source_workflow import proposal_context
        task = SimpleNamespace(key="test")
        report = {"plan": {}, "tolerance_record": {}, "timing": {"shapes": []}}
        parent = SimpleNamespace(files=self.code)
        profile = {"shape_id": "R07", "observations": [{"id":"measured", "value":27}, {"id":"missing", "value":None}]}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            raw = b'{"traceEvents":[]}'
            (directory / "trace.json").write_bytes(raw)
            (directory / "metadata.json").write_text(json.dumps(
                {"artifacts":{"trace.json": hashlib.sha256(raw).hexdigest()}}))
            for mode in ("F0", "F1", "F2", "F3"):
                context, facts = proposal_context(task, report, parent, profile, mode=mode, profile=directory,
                                                  allow_patch=False, instruction="")
                self.assertEqual("normal_timing" in context, mode != "F0")
                self.assertEqual("raw_profile" in context, mode == "F2")
                self.assertEqual("profile" in context, mode == "F3")
                self.assertEqual("measured" in facts, mode == "F3")
                self.assertNotIn("missing", facts)
