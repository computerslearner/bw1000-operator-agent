"""Unit tests for isolated Week 4 Tool-Calling managed harness (stdlib unittest)."""
import difflib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from optimization.candidates import CandidateStore
from harness.core_guard import snapshot_core, verify_core
from harness.validator import validate_proposal_and_patch
from harness.ledger import RunLedger
from harness.tools import ManagedSessionState
from harness.agent_loop import call_model_with_guards


PARENT_ID = "e558df68c5ad2ae1c812751d1eab98310ce6758db5d8ef38d94a7035c640b9d9"


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent_bundle = CandidateStore().load(PARENT_ID)

    def test_core_guard_detects_extra_or_modified_file(self):
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            (tmp_path / "README.md").write_text("v1\n", encoding="utf-8")
            (tmp_path / "agent").mkdir()
            (tmp_path / "agent" / "a.py").write_text("x = 1\n", encoding="utf-8")
            base = snapshot_core(tmp_path)
            verify_core(tmp_path, base)

            (tmp_path / "agent" / "__pycache__").mkdir()
            pyc = tmp_path / "agent" / "__pycache__" / "a.cpython-310.pyc"
            pyc.write_bytes(b"pyc")
            with self.assertRaisesRegex(RuntimeError, "new files"):
                verify_core(tmp_path, base)
            pyc.unlink()

            (tmp_path / "agent" / "a.py").write_text("x = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "modified"):
                verify_core(tmp_path, base)

    def test_validator_rejects_missing_hypothesis_and_bad_diff(self):
        ok, errors, patched = validate_proposal_and_patch(
            self.parent_bundle.files,
            self.parent_bundle.manifest["entry"],
            {"hypothesis": "", "expected_observation": "valid obs", "falsification": "valid fals", "unified_diff": "not a diff"},
        )
        self.assertFalse(ok)
        self.assertIsNone(patched)
        self.assertTrue(any("hypothesis" in e for e in errors), errors)
        self.assertTrue(any("patch" in e.lower() or "diff" in e.lower() for e in errors), errors)

    def test_validator_rejects_shape_hardcoding_and_torch_sum(self):
        entry = self.parent_bundle.manifest["entry"]
        src = self.parent_bundle.files[entry].decode("utf-8")

        bad_shape_src = src.replace(
            "    if threads > 1024:",
            "    if n == 16384:\n        threads = 256\n    if threads > 1024:",
        )
        diff1 = "".join(difflib.unified_diff(
            src.splitlines(True), bad_shape_src.splitlines(True),
            fromfile=f"a/{entry}", tofile=f"b/{entry}",
        ))
        ok1, err1, _ = validate_proposal_and_patch(
            self.parent_bundle.files, entry,
            {
                "hypothesis": "test hypothesis",
                "expected_observation": "valid obs",
                "falsification": "valid fals",
                "unified_diff": diff1,
                "plan": {"block": 256, "threads": 128},
            },
        )
        self.assertFalse(ok1)
        self.assertTrue(any("hardcod" in e.lower() or "16384" in e for e in err1), err1)

        bad_torch_src = src.replace(
            '    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]',
            '    _ = torch.sum\n    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]',
        )
        diff2 = "".join(difflib.unified_diff(
            src.splitlines(True), bad_torch_src.splitlines(True),
            fromfile=f"a/{entry}", tofile=f"b/{entry}",
        ))
        ok2, err2, _ = validate_proposal_and_patch(
            self.parent_bundle.files, entry,
            {
                "hypothesis": "test hypothesis",
                "expected_observation": "valid obs",
                "falsification": "valid fals",
                "unified_diff": diff2,
                "plan": {"block": 256, "threads": 128},
            },
        )
        self.assertFalse(ok2)
        self.assertTrue(any("torch.sum" in e for e in err2), err2)

    def test_ledger_classifies_length_truncation_and_expands_max_tokens(self):
        ledger = RunLedger(max_new_candidates=2, max_tool_calls=24, max_retries_per_step=3)
        calls = []

        def fake_transport(req_body: dict) -> dict:
            calls.append(req_body["max_tokens"])
            if len(calls) == 1:
                return {
                    "id": "resp-1",
                    "model": "Qwen3.8-Flash-Next",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "cut"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 8192, "total_tokens": 8292},
                }
            return {
                "id": "resp-2",
                "model": "Qwen3.8-Flash-Next",
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "inspect_history_index", "arguments": "{}"}}],
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
            }

        msg = call_model_with_guards(
            model_cfg={"name": "Qwen3.8-Flash-Next", "max_tokens": 8192, "thinking_token_budget": 2048, "temperature": 0.2, "enable_thinking": True},
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            ledger=ledger,
            transport_fn=fake_transport,
            admission_fn=lambda: {"running": 0, "waiting": 0},
        )
        self.assertEqual(calls, [8192, 16384])
        self.assertEqual(ledger.counts["length_truncations"], 1)
        self.assertEqual(ledger.token_totals["total_tokens"], 8592)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "inspect_history_index")

    def test_state_guard_blocks_benchmark_before_gate_and_archive_without_3_windows(self):
        with TemporaryDirectory() as td:
            state = ManagedSessionState.for_unit_test(
                out_dir=Path(td),
                parent_id=PARENT_ID,
                shapes=("R05", "R06", "R07"),
                max_new_candidates=2,
            )
            res_pair = state.dispatch_tool("run_paired_confirmation", {"candidate_id": "deadbeef" * 8})
            self.assertFalse(res_pair["ok"])
            self.assertTrue("gate" in res_pair["error"].lower() or "evaluated" in res_pair["error"].lower(), res_pair)

            res_arch = state.dispatch_tool("finalize_decision", {
                "action": "archive_candidate",
                "selected_candidate_id": "deadbeef" * 8,
                "stop_reason": "claiming gain without 3 windows",
            })
            self.assertFalse(res_arch["ok"])
            self.assertTrue(
                "window" in res_arch["error"].lower() or "confirm" in res_arch["error"].lower() or "evaluated" in res_arch["error"].lower(),
                res_arch,
            )



    def test_extract_eval_failure_surfaces_report_error_and_worker_log(self):
        import json
        from harness.tools import extract_eval_failure_details
        with TemporaryDirectory() as td:
            rep_dir = Path(td)
            wlog = rep_dir / "worker.log"
            wlog.write_text("Traceback: UnboundLocalError: threads\n", encoding="utf-8")
            rep = rep_dir / "report.json"
            rep.write_text(json.dumps({
                "status": "compile_fail",
                "stage": "compile",
                "error": "UnboundLocalError(\"local variable 'threads' referenced before assignment\")",
                "process": {"log": str(wlog)},
            }), encoding="utf-8")
            details = extract_eval_failure_details(rep)
            self.assertEqual(details["status"], "compile_fail")
            self.assertEqual(details["stage"], "compile")
            self.assertIn("UnboundLocalError", details["error"])
            self.assertEqual(details["worker_log_path"], str(wlog))
            self.assertIn("UnboundLocalError", details["worker_log_tail"])



    def test_summarize_comparison_report_supports_single_shape_and_p90(self):
        from harness.tools import summarize_comparison_report
        samples_ref = [10.0 + 0.1 * i for i in range(15)]
        samples_cnd = [9.0 + 0.1 * i for i in range(15)]
        fake_report = {
            "status": "diagnostic_measured",
            "shape_selection": "R07",
            "full_shape_ids": [f"R0{i}" for i in range(1, 9)],
            "timing": {
                "shapes": [{
                    "shape_id": "R07",
                    "reference": {"wall_group_mean_us": {"samples_us": samples_ref}},
                    "candidate": {"wall_group_mean_us": {"samples_us": samples_cnd}},
                }]
            },
        }
        res = summarize_comparison_report(fake_report)
        self.assertIn("R07", res["shapes"])
        self.assertGreater(res["shapes"]["R07"]["reference"]["p90_us"], res["shapes"]["R07"]["reference"]["median_us"])
        self.assertGreater(res["shapes"]["R07"]["speedup"], 1.0)


if __name__ == "__main__":
    unittest.main()
