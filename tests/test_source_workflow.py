import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.source_workflow import execute_stage, proposal_patch
from optimization.jobs import device_slot, run_stage


class SourceWorkflowTests(unittest.TestCase):
    def test_eof_delimiter_tolerance_preserves_exact_line_matching(self):
        from optimization.candidates import apply_diff
        proposal = {
            "action":"patch","reason":"EOF","hypothesis":"EOF","expected_observation":"EOF",
            "falsification":"EOF","evidence_ids":["case"],
            "edits":[{"path":"kernel.py","before":"x = 1\n# END\n","after":"x = 2\n# END\n"}],
        }
        original = b"x = 1\n# END"
        with self.assertRaises(ValueError):
            proposal_patch(proposal, {"kernel.py":original}, {"case"}, allow_patch=True)
        patch_bytes = proposal_patch(proposal, {"kernel.py":original}, {"case"}, allow_patch=True,
                                     infer_line_endings=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel.py").write_bytes(original)
            apply_diff(root, patch_bytes)
            self.assertEqual((root / "kernel.py").read_bytes(), b"x = 2\n# END\n")
        for bad in (b"x = 1\n# ENDING", b"x = 1\n# END\nx = 1\n# END"):
            with self.assertRaises(ValueError):
                proposal_patch(proposal, {"kernel.py":bad}, {"case"}, allow_patch=True,
                               infer_line_endings=True)

    def test_image_requires_immutable_identity_and_runtime_keeps_editable_paths(self):
        from optimization.isolation import DEFAULT_IMAGE, scoring_image, bind_runtime
        self.assertEqual(scoring_image({}), DEFAULT_IMAGE)
        identity = "sha256:" + "a" * 64
        self.assertEqual(scoring_image({"HLK_SCORING_IMAGE": identity}), identity)
        for bad in ("latest", "runtime:latest", "", "sha256:" + "A" * 64):
            with self.assertRaises(ValueError):
                scoring_image({"HLK_SCORING_IMAGE": bad})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "actual").mkdir()
            (root / ".venv").symlink_to(root / "actual", target_is_directory=True)
            bound = []
            with patch("optimization.isolation.ROOT", root):
                bind_runtime(lambda src, dst: bound.append((src, dst)), [".venv"])
            self.assertEqual(bound, [(root / "actual", root / ".venv"),
                                     (root / "actual", root / "actual")])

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

    def test_campaign_line_endings_round_trip_through_git(self):
        from optimization.candidates import apply_diff
        for src, before, after, expected in (
            ("a\nb", "b", "c", "a\nc"),
            ("a\nb", "b", "c\n", "a\nc\n"),
            ("a\nb", "a\nb", "c", "c"),
            ("a\nb", "b", "", "a\n"),
            ("a\nb", "a", "c", "c\nb"),
            ("a\nb\n", "b", "c", "a\nc\n"),
        ):
            with self.subTest(src=src, before=before, after=after), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "kernel.py"
                path.write_bytes(src.encode())
                edit = {"path": path.name, "before": before, "after": after}
                patch_data = proposal_patch({**self.proposal, "edits": [edit]}, {path.name: src.encode()},
                                            {"case"}, allow_patch=True, infer_line_endings=True)
                apply_diff(root, patch_data)
                self.assertEqual(expected.encode(), path.read_bytes())

    def test_campaign_rejects_partial_and_ambiguous_final_line(self):
        for src, before in ((b"abc", "ab"), (b"abc", "bc"), (b"x\nx", "x"), (b"a\na\na", "a\na")):
            with self.subTest(src=src, before=before), self.assertRaisesRegex(ValueError, "unique"):
                edit = {"path": "kernel.py", "before": before, "after": "z"}
                proposal_patch({**self.proposal, "edits": [edit]}, {"kernel.py": src},
                               {"case"}, allow_patch=True, infer_line_endings=True)
        with self.assertRaisesRegex(ValueError, "complete"):
            edit = {"path": "kernel.py", "before": "b", "after": "c"}
            proposal_patch({**self.proposal, "edits": [edit]}, {"kernel.py": b"a\nb"}, {"case"}, allow_patch=True)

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


    def test_stage_recovers_published_report_before_receipt_at_attempt_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # The evaluator publishes its report before returning to the controller.
            def publish(argv, log, **kwargs):
                run_id = argv[argv.index("--run-id") + 1]
                path = root / "reports/evaluations" / run_id / "report.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"run_id": run_id, "status": "provisional_pass"}))
                raise KeyboardInterrupt

            arguments = ["runner.evaluate", "evaluation", "--task", "test"]
            with patch("agent.source_workflow.ROOT", root), patch(
                "agent.source_workflow.run_command", side_effect=publish
            ) as runner:
                with self.assertRaises(KeyboardInterrupt):
                    execute_stage(root, *arguments, maximum_attempts=1)
                path, report = execute_stage(root, *arguments, maximum_attempts=1)
                self.assertEqual(report["status"], "provisional_pass")
                self.assertEqual(path.parent.name, report["run_id"])
                runner.assert_called_once()
            stage = json.loads((root / "evaluation.stage.json").read_text())
            self.assertEqual(len(stage["attempts"]), 1)
            self.assertEqual(stage["attempts"][0]["status"], "completed")
            path.write_text('{"status":"modified"}')
            with self.assertRaisesRegex(ValueError, "changed"):
                execute_stage(root, *arguments, maximum_attempts=1)

    def test_incomplete_comparison_is_retried_with_a_distinct_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_ids = []

            def publish(argv, log, **kwargs):
                run_id = argv[argv.index("--run-id") + 1]
                run_ids.append(run_id)
                path = root / "reports/comparisons" / run_id / "report.json"
                path.parent.mkdir(parents=True)
                report = {"run_id": run_id, "status": "running"}
                if len(run_ids) == 1:
                    path.write_text(json.dumps(report))
                    raise KeyboardInterrupt
                report.update(status="diagnostic_measured", device_after={}, cost_seconds=1)
                path.write_text(json.dumps(report))
                return {"status": "passed"}

            arguments = ["runner.compare", "comparison", "--experiment", "source-bundle"]
            with patch("agent.source_workflow.ROOT", root), patch(
                "agent.source_workflow.run_command", side_effect=publish
            ):
                with self.assertRaises(KeyboardInterrupt):
                    execute_stage(root, *arguments)
                self.assertEqual(execute_stage(root, *arguments)[1]["status"], "diagnostic_measured")
                self.assertEqual(len(set(run_ids)), 2)

    def test_stage_rejects_a_report_from_another_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def publish(argv, log, **kwargs):
                run_id = argv[argv.index("--run-id") + 1]
                path = root / "reports/evaluations" / run_id / "report.json"
                path.parent.mkdir(parents=True)
                path.write_text('{"run_id":"other","status":"provisional_pass"}')
                return {"status": "passed"}

            with patch("agent.source_workflow.ROOT", root), patch(
                "agent.source_workflow.run_command", side_effect=publish
            ):
                with self.assertRaisesRegex(ValueError, "run ID"):
                    execute_stage(root, "runner.evaluate", "evaluation", "--task", "test")


    def test_isolated_check_uses_container_identity_and_assigned_render_node(self):
        from types import SimpleNamespace
        from optimization.isolation import DEVICES, IMAGE, container_command

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            candidate = SimpleNamespace(directory=directory / "candidate", id="candidate-id",
                                        manifest={"task_key": "test"})
            with patch("optimization.isolation.os.getuid", return_value=1234), patch(
                "optimization.isolation.os.getgid", return_value=2345
            ):
                command = container_command(directory, candidate, directory / "spec.md", "run-id",
                                            {"block": 256, "threads": 128})
            self.assertIn("hcu-worker:x:1234:2345:", (directory / "passwd").read_text())
            self.assertIn(f"type=bind,source={directory / 'passwd'},target=/etc/passwd,readonly", command)
            self.assertIn("/jit:rw,exec,nosuid,nodev,mode=1777,size=512m", command)
            self.assertEqual([command[i + 1] for i, arg in enumerate(command) if arg == "--device"],
                             [f"{device}:{device}:rw" for device in DEVICES])
            self.assertEqual(len(DEVICES), 3)
            self.assertIn("/dev/kfd",DEVICES)
            self.assertTrue(any(p.startswith("/dev/dri/renderD") for p in DEVICES))
            for required in ("--network=none", "--read-only", "--cap-drop=ALL", IMAGE, "--check-only"):
                self.assertIn(required, command)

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
