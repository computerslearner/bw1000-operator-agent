import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import generation_verified as verified
from agent.generation_evidence import ref
from runner.contract import report_run_id
from runner.process import save


class VerifiedGenerationTests(unittest.TestCase):
    def test_metrics_require_both_complete_finite_counts(self):
        body = b'vllm:num_requests_running{engine="0"} 1\nvllm:num_requests_running{engine="1"} 2\nvllm:num_requests_waiting 0\n'
        with patch.object(verified.urllib.request, "urlopen", return_value=io.BytesIO(body)):
            self.assertEqual(verified.occupancy("http://unit"), {"running": 3, "waiting": 0})
        for invalid in (body.replace(b"waiting", b"other"), body.replace(b" 2", b" nan"), body.replace(b" 2", b" -2")):
            with patch.object(verified.urllib.request, "urlopen", return_value=io.BytesIO(invalid)):
                with self.assertRaises(ValueError):
                    verified.occupancy("http://unit")

    def test_deferred_and_unknown_trials_do_not_spend_calls(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(verified.generation_flow, "execute", side_effect=AssertionError):
            root = Path(tmp)
            rid = report_run_id()
            w = root / rid
            w.mkdir()
            save(w/"config.json", {"model":{"base_url":"http://unit/v1","generation_check_only":True}})
            state = {"origin":"model","status":"awaiting_model","requires_direct_source":True,"model_calls":0,"config":ref(w/"config.json")}
            save(w/"generation.json", state)
            with patch.object(verified.generation, "RUNS", root):
                with patch.object(verified, "occupancy", return_value={"running":1,"waiting":1}):
                    self.assertEqual(verified.run(rid, 3)["reason"], "busy")
                with patch.object(verified, "occupancy", side_effect=TimeoutError):
                    self.assertEqual(verified.run(rid, 3)["reason"], "metrics_unavailable")
                key = hashlib.sha256(b"http://unit").hexdigest()
                with verified.device_slot(root/".admission"/(key+".lock")), patch.object(verified,"occupancy",side_effect=AssertionError):
                    self.assertEqual(verified.run(rid, 3)["reason"], "local_slot_busy")
                self.assertEqual(json.loads((w/"generation.json").read_bytes()), state)
                state.update(status="model_result_unknown", model_calls=1)
                save(w/"generation.json", state)
                with patch.object(verified, "occupancy", side_effect=AssertionError):
                    self.assertEqual(verified.run(rid, 3)["status"], "model_result_unknown")

    def test_independent_failure_stops_without_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rid = report_run_id()
            w = root/rid
            w.mkdir()
            save(w/"config.json", {"model":{"base_url":"http://unit","generation_check_only":True}})
            save(w/"generation.json", {"id":rid,"origin":"model","status":"provisional_pass","requires_direct_source":True,
                                        "model_calls":1,"candidate":"candidate","config":ref(w/"config.json")})
            save(w/"verified-shapes.json", {"status":"correctness_failed"})
            with patch.object(verified.generation, "RUNS", root), patch.object(verified,"occupancy",side_effect=AssertionError), patch.object(verified,"check_shapes",return_value={"status":"correctness_failed"}):
                self.assertEqual(verified.run(rid,3)["status"],"correctness_failed")

    def test_enrolled_delivery_and_timing_reject_an_engineering_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rid = report_run_id()
            w = root / rid
            w.mkdir()
            save(w / "generation.json", {"origin":"model","status":"provisional_pass","requires_direct_source":True})
            save(w / "verified-shapes.json", {"status":"pending"})
            with patch.object(verified.generation, "RUNS", root), patch.object(verified, "check_shapes", return_value={"status":"correctness_failed"}):
                for handoff in (verified.generation.deliver, verified.generation.complete_evaluation):
                    with self.assertRaisesRegex(ValueError, "engineering shape"):
                        handoff(rid)

    def test_shared_default_dispatches_one_request_and_keeps_unknown_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rid=report_run_id();folder=root/rid;folder.mkdir()
            save(folder/"config.json",{"model":{"base_url":"http://unit/v1","generation_check_only":True}})
            state={"id":rid,"origin":"model","status":"awaiting_model","requires_direct_source":True,
                   "model_calls":0,"config":ref(folder/"config.json")}
            save(folder/"generation.json",state)
            def execute(directory, prior):
                after=dict(prior,status="model_result_unknown",model_calls=1)
                save(directory/"generation.json",after)
                return after
            with patch.object(verified.generation,"RUNS",root), patch.object(verified,"occupancy",return_value={"running":4,"waiting":0}), patch.object(verified.generation_flow,"execute",side_effect=execute) as call:
                out=verified.run(rid,3)
            self.assertEqual(out["status"],"model_result_unknown")
            self.assertEqual(out["model_calls"],1)
            self.assertEqual(call.call_count,1)
            receipt=json.loads((folder/"admission.jsonl").read_text())
            self.assertEqual(receipt["policy"],"one_request_when_no_waiters")
            self.assertEqual(receipt["counts"],{"running":4,"waiting":0})
