import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from agent import generation, generation_verified, source_shape_check
from agent.generation_evidence import ref
from runner.process import save
from tasks.swiglu_fp16_v1 import reference as swiglu


class EngineeringGenerationTests(unittest.TestCase):
    def test_extension_interface_and_malformed_inputs(self):
        gate, up = swiglu.make_inputs({"T":3,"I":7,"pattern":"extremes"})
        swiglu.validate_inputs(gate, up)
        expected=(gate.float()*gate.float().sigmoid()*up.float()).half()
        torch.testing.assert_close(swiglu.reference(gate, up),expected,rtol=0,atol=0)
        for bad in (up[:1],up.t(),up.float(),up[:, :1].expand_as(up),torch.full_like(up,float("nan")),
                    torch.full_like(up,8.5),up[:0]):
            with self.subTest(bad=bad.shape), self.assertRaises(ValueError):
                swiglu.validate_inputs(gate,bad)

    def test_new_task_prepares_without_kernel_and_sealed_inputs(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(generation,"RUNS",Path(temp)):
            state=generation.prepare("swiglu_fp16_v1")
            folder=Path(temp)/state["id"]
            request=json.loads((folder/"prepared_request.json").read_bytes())
            payload=json.loads(request["messages"][-1]["content"])
            self.assertEqual(state["model_calls"],0)
            self.assertEqual(payload["input_order"],["gate","up"])
            self.assertEqual(payload["shape_axes"],["T","I"])
            self.assertNotIn("example",payload)
            self.assertNotIn("gate-order-tail",str(payload))
            self.assertNotIn("@T.prim_func",payload["reference"])
            with self.assertRaisesRegex(ValueError,"missing engineering shape receipt"):
                generation_verified.require_on_handoff(folder,state)

    def test_shared_admission_is_scoped_to_the_frozen_request(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            state={"prepared_sha256":"first"}
            self.assertEqual(generation_verified.admission_mode(home,state),"one_request_when_no_waiters")
            save(home/"shared-admission.json",{"id":home.name,"prepared_sha256":"first",
                 "policy":"one_request_when_no_waiters"})
            self.assertEqual(generation_verified.admission_mode(home,state),"one_request_when_no_waiters")
            with self.assertRaisesRegex(ValueError,"frozen trial"):
                generation_verified.admission_mode(home,{"prepared_sha256":"other"})

    def test_engineering_rejection_overrides_development_flags_in_show(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            binding=dict(run_id="r",task="t",candidate="c",delivery={"sha256":"delivery"})
            state=dict(id="r",task="t",candidate="c",delivery_receipt=binding["delivery"],
                       status="provisional_pass",deliverable=True)
            save(home/"report.json",dict(binding,status="correctness_failed",passed=False))
            save(home/"verified-shapes.json",dict(binding=binding,status="correctness_failed",report=ref(home/"report.json")))
            view=generation_verified.status_view(home,state)
            self.assertFalse(view["deliverable"])
            self.assertEqual(view["engineering_status"],"correctness_failed")
            self.assertTrue(state["deliverable"])
            with self.assertRaisesRegex(ValueError,"different source"):
                generation_verified.status_view(home,dict(state,candidate="other"))

    def test_consumer_requires_the_original_receipt(self):
        from optimization import generated_source
        from runner.contract import report_run_id
        with tempfile.TemporaryDirectory() as d, patch.object(generated_source,"RUNS",Path(d)):
            rid=report_run_id()
            home=Path(d)/rid
            home.mkdir()
            save(home/"generation.json",{"origin":"model","status":"provisional_pass","delivery_receipt":{"sha256":"old"}})
            for wrong in (None,{"sha256":"new"}):
                with self.assertRaisesRegex(ValueError,"receipt"):
                    generated_source.receive(rid,wrong)

    def test_bound_suite_and_input_hash_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            save(home/"freeze.json",{"tasks":{}})
            save(home/"cfg.json",{"engineering_freeze":ref(home/"freeze.json")})
            state={"config":ref(home/"cfg.json"),"task":"matmul_v1"}
            with patch.object(source_shape_check,"ENGINEERING_SUITE",home):
                self.assertEqual(source_shape_check.suite_for(state),home)
                save(home/"freeze.json",{"tasks":{"extra":{}}})
                with self.assertRaisesRegex(ValueError,"hash changed"):
                    source_shape_check.suite_for(state)
            self.assertNotEqual(source_shape_check.digest_inputs({"a":"one"}),
                                source_shape_check.digest_inputs({"a":"two"}))
