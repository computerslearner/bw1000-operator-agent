import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import source_campaign
from optimization import study_runtime as runtime
from optimization.thesis_study import published_prefix
from runner.process import save


class StudyRuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "campaign.json"
        self.config = {"model":{"base_url":"http://unused/v1"}}
        self.state = {
            "spec":{"limits":{"wall":60,"model":2,"patch":1,"profile":0,"pair":0},"mode":"F0"},
            "started":time.time(),"status":"ready","pending":None,"turns":[],"history":[],
            "used":{"model":0,"patch":0,"profile":0,"pair":0}, "candidates":{}
        }
        save(self.path,self.state)
        location = patch.object(source_campaign, "location", return_value=self.root)
        location.start()
        self.addCleanup(location.stop)

    def test_expired_admission_never_reserves_a_request(self):
        def admission():
            return runtime.model_slot(self.root,self.config,time.monotonic()-1,"feedback")
        with patch.object(source_campaign, "ask") as send:
            state = source_campaign.resume("case", model_turn=admission)
        send.assert_not_called()
        self.assertEqual((state["reason"],state["used"]["model"],state["turns"]),("model_admission_deadline",0,[]))

    def test_pause_during_request_finishes_it_once_and_drains_before_scoring(self):
        def ask(state,folder):
            save(folder/"request.json", {"sent":True})
            (self.root/".pause-requested").touch()
            return {"kind":"stop","candidate_id":"baseline","reason":"finished"}
        checkpoint = lambda:runtime.checkpoint(self.root)
        with patch.object(source_campaign, "ask", side_effect=ask) as send:
            with self.assertRaises(runtime.StudyPaused):
                source_campaign.resume("case",checkpoint=checkpoint)
            saved = json.loads(self.path.read_bytes())
            self.assertEqual((saved["pending"],saved["used"]["model"]),("execute",1))
            (self.root/".pause-requested").unlink()
            result = source_campaign.resume("case",checkpoint=checkpoint)
            self.assertEqual(result["reason"],"finished")
            self.assertEqual(send.call_count,1)

    def test_known_dispatch_is_reconciled_even_after_wall_expiry(self):
        (self.root/"1").mkdir()
        save(self.root/"1/request.json", {"sent":True})
        self.state.update(started=0,pending="model",turns=[{"number":1}])
        self.state["used"]["model"]=1
        save(self.path,self.state)
        with patch.object(source_campaign, "ask", side_effect=ConnectionError("unknown")):
            result=source_campaign.resume("case",model_turn=lambda:self.fail("admission after dispatch"))
        self.assertEqual((result["reason"],result["turns"][0]["usage"]),("model_result_unknown",{}))

    def test_deterministic_stop_is_opt_in(self):
        self.state["spec"].update(deterministic_stop=True,matched_actions=True)
        self.state["used"]["patch"]=1
        save(self.path,self.state)
        with patch.object(source_campaign, "ask") as send:
            result=source_campaign.resume("case")
        send.assert_not_called()
        self.assertEqual(result["reason"],"only_stop_available")

    def test_status_distinguishes_admitted_from_recorded_request(self):
        self.state.update(turns=[{"number":1}],pending="model")
        save(self.path,self.state)
        runtime.progress(self.root,"feedback","model_admitted",campaign=str(self.path))
        (self.root/"1").mkdir()
        save(self.root/"1/request.json",{})
        self.assertEqual(runtime.status(self.root)["operations"]["feedback"]["phase"],"awaiting_response")
        save(self.root/"1/response.json",{})
        self.assertEqual(runtime.status(self.root)["operations"]["feedback"]["phase"],"response_received")

    def test_partial_metrics_do_not_report_idle(self):
        running='vllm:num_requests_running{engine="0"} 0'
        waiting='vllm:num_requests_waiting{engine="0"} 0'
        self.assertFalse(runtime.idle_metrics(running))
        self.assertFalse(runtime.idle_metrics(running+'\n'+waiting+'\n'+running[:-1]+'1'))
        self.assertTrue(runtime.idle_metrics(running+'\n'+waiting))

    def test_resume_rejects_out_of_order_matrix(self):
        save(self.root/"matrix.json",{"rows":[{"x":2}]})
        with self.assertRaises(ValueError):
            published_prefix(self.root/"matrix.json",[(1,),(2,)],("x",))

    def test_compiler_cache_is_bound_to_source_shape_flags_and_architecture(self):
        from types import SimpleNamespace
        from optimization.device_worker import package_key
        candidate = SimpleNamespace(manifest_sha256="a", manifest={"entry":"kernel.py"})
        args = [candidate, {"threads":128}, {"s":{"shape":[5],"io":[["float16"]]}}, {"arch":"gfx936","compiler":"v1"}]
        key = package_key(*args)
        for i, replacement in enumerate((SimpleNamespace(manifest_sha256="b",manifest=candidate.manifest),
                                         {"threads":64}, {"s":{"shape":[6],"io":[["float16"]]}},
                                         {"arch":"gfx936","compiler":"v2"})):
            updated = list(args)
            updated[i] = replacement
            self.assertNotEqual(package_key(*updated), key)
