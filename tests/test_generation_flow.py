import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from agent import generation, generation_flow
from agent.advisor import Advisor
from optimization.candidates import CandidateStore
from runner.process import save


class GenerationFlowTests(unittest.TestCase):
    def test_partial_shape_patch_requires_new_geometry_guard(self):
        from agent.source_preflight import validate_shape_scope
        rows = [
            {"shape_id": "M03", "values": [1024, 256]},
            {"shape_id": "L03", "values": [4096, 1024]},
            {"shape_id": "S01", "values": [1, 128]},
        ]
        decision = {"candidate_scope": "shape_family",
                    "affected_shapes": ["M03", "L03"],
                    "unchanged_shapes": ["S01"]}
        parent = {"kernel.py": b"def build(m,n,block=1,threads=1):\n    return m+n\n"}
        child = {"kernel.py": b"def build(m,n,block=1,threads=1):\n    rows_per_block=2\n    return m+n\n"}
        with self.assertRaisesRegex(ValueError, "explicit if/elif"):
            validate_shape_scope(parent, child, decision, rows)
        guarded = {"kernel.py": b"def build(m,n,block=1,threads=1):\n    if (m,n) in ((1024,256),(4096,1024)):\n        rows_per_block=2\n    return m+n\n"}
        self.assertIsNone(validate_shape_scope(parent, guarded, decision, rows))

    def test_bad_patch_is_a_recoverable_decision_error(self):
        from agent.source_preflight import validate_sources
        with self.assertRaisesRegex(ValueError, "invalid candidate generated.py:3:"):
            validate_sources({"generated.py":b"def build(n,block,threads):\n    for i in range(n):\n    return n\n"},
                             "generated.py")

    def test_archived_parent_reconstruction_does_not_grant_delivery(self):
        from agent.generation_contract import source_bundle
        src = ("def build(n, block, threads):\n"
               "    def kernel(*inputs, output):\n        return None\n    return kernel\n")
        with self.assertRaisesRegex(ValueError, "keyword-only"):
            source_bundle(src)
        self.assertEqual(source_bundle(src, archived_parent=True)["files"][0]["content"], src)
        with self.assertRaises(ValueError):
            source_bundle("import os\n"+src, archived_parent=True)

    def test_tilelang_cast_order(self):
        from agent.source_preflight import validate_sources
        def check(expr):
            src = "import tilelang.language as T\ndef build(n, block, threads):\n    return "+expr+"\n"
            return validate_sources({"generated.py":src.encode()}, "generated.py", 1)
        check("T.cast(0, 'float16')")
        check("T.Cast('float16', n)")
        with self.assertRaisesRegex(ValueError, "cast argument order"):
            check("T.cast('float16', n)")

    def test_returned_kernel_cannot_require_keyword_output(self):
        from agent.source_preflight import validate_sources
        def check(arguments, extra=""):
            text = ("def build(n, block=256, threads=128):\n"
                    f"    def kernel({arguments}):\n        return None\n"
                    + extra + "    return kernel\n")
            return validate_sources({"generated.py": text.encode()}, "generated.py", 1)
        with self.assertRaisesRegex(ValueError, "keyword-only.*output"):
            check("*inputs, output")
        check("x, output")
        check("*args, stream=None")
        check("*inputs, output", "    kernel = wrap(kernel)\n")

    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        store=CandidateStore(self.root/"candidates")
        self.stack.enter_context(patch.object(generation,"RUNS",self.root/"runs"))
        self.stack.enter_context(patch.object(generation,"CandidateStore",return_value=store))
        self.stack.enter_context(patch.object(generation_flow,"CandidateStore",return_value=store))
        self.stack.enter_context(patch.object(generation_flow,"ROOT",self.root))
        self.count=0

    def response(self,version=1):
        return {"entry":"kernel.py","files":[{"path":"kernel.py","content":
            f"def build(n, *, block=256, threads=128):\n    return {version}\n# END_GENERATED_MODULE\n"}],
            "build_notes":"fixture","reason":"fixture"}

    def model(self,payload,directory,seconds):
        self.count+=1
        body=generation.generation_advisor(generation.read(generation.CONFIG)["model"]).request_data(payload)
        save(directory/"request.json",body)
        response=self.response(self.count)
        save(directory/"response.json",{"model":"fixture","usage":{"total_tokens":11},"choices":[
            {"finish_reason":"stop","message":{"content":json.dumps(response)}}]})
        return response,{"total_tokens":11}

    def evaluate(self,work,adapter,candidate,plan,run_id,status="provisional_pass",interrupt=False,check_only=False):
        path=self.root/"reports/evaluations"/run_id/"report.json"
        path.parent.mkdir(parents=True)
        data={"status":status,"source_candidate_id":candidate.id,"source_manifest_sha256":candidate.manifest_sha256,
              "task_hash":candidate.manifest["task_hash"],"plan":plan,"correctness":{"cases":[]}}
        save(path,data)
        if interrupt:
            raise KeyboardInterrupt()
        return path,data

    def test_registered_source_can_wait_without_device_or_model_redispatch(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        with patch.object(Advisor,"propose",side_effect=self.model), patch.object(
                generation,"evaluate",side_effect=self.evaluate) as device:
            for _ in range(2):
                paused=generation.resume(state["id"],defer_device=True)
                self.assertEqual(paused["status"],"awaiting_device")
                self.assertNotIn("evaluation",paused)
            self.assertEqual(generation.repair(state["id"])["status"],"awaiting_device")
            device.assert_not_called()
            done=generation.resume(state["id"])
            self.assertEqual(done["candidate"],paused["candidate"])
            self.assertEqual(done["status"],"provisional_pass")
            self.assertEqual((self.count,device.call_count),(1,1))

    def test_preflight_recheck_allows_one_deferred_repair(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        with patch.object(Advisor,"propose",side_effect=self.model), patch.object(
                generation,"evaluate",side_effect=self.evaluate) as device:
            first=generation.resume(state["id"],defer_device=True)
            with patch("agent.source_preflight.validate_sources",side_effect=ValueError("bad ABI")):
                bad=generation.resume(state["id"],defer_device=True)
            self.assertEqual(bad["status"],"preflight_failed")
            fixed=generation.repair(state["id"],defer_device=True)
            self.assertNotEqual(first["candidate"],fixed["candidate"])
            self.assertEqual(fixed["status"],"awaiting_device")
            device.assert_not_called()
            self.assertEqual(generation.resume(state["id"])["status"],"provisional_pass")
            self.assertEqual((self.count,device.call_count),(2,1))

    def test_report_publication_crash_recovers_without_model_or_device_redispatch(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        with patch.object(Advisor,"propose",side_effect=self.model), patch.object(
                generation,"evaluate",side_effect=lambda *a,**kw:self.evaluate(*a,interrupt=True,**kw)) as device:
            with self.assertRaises(KeyboardInterrupt):
                generation.resume(state["id"])
            result=generation.resume(state["id"])
            self.assertEqual(result["status"],"provisional_pass")
            self.assertEqual((self.count,device.call_count),(1,1))
            self.assertEqual(result["model_calls"],1)

    def test_response_crash_is_replayed_without_a_second_model_call(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        model=Advisor(generation.read(generation.CONFIG)["model"])
        raw=json.dumps({"model":model.config["name"],"choices":[{"finish_reason":"stop","message":{
            "content":self.response()["files"][0]["content"] if model.config.get("generation_output")=="python_module" else json.dumps({"source":self.response()["files"][0]["content"]}) if model.config.get("generation_output")=="module_json" else json.dumps({"source_lines":self.response()["files"][0]["content"].splitlines()}) if model.config.get("generation_output")=="source_lines_json" else json.dumps(self.response())}}],"usage":{"total_tokens":11}}).encode()
        def dispatch(config,body,timeout):
            return raw
        with patch("agent.model_backends.ChatCompletionsBackend.dispatch",side_effect=dispatch) as send, patch.object(
                generation,"register",side_effect=KeyboardInterrupt), patch.object(generation,"evaluate",side_effect=self.evaluate):
            with self.assertRaises(KeyboardInterrupt):
                generation.resume(state["id"])
        with patch("agent.model_backends.ChatCompletionsBackend.dispatch",side_effect=AssertionError("redispatch")), patch.object(
                generation,"evaluate",side_effect=self.evaluate):
            result=generation.resume(state["id"])
        self.assertEqual(result["status"],"provisional_pass")
        self.assertEqual(send.call_count,1)

    def test_correctness_failure_repairs_source_and_preserves_lineage(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        calls=[]
        def score(*args,**kwargs):
            calls.append(args[2].id)
            return self.evaluate(*args,status="numeric_fail" if len(calls)==1 else "provisional_pass",**kwargs)
        with patch.object(Advisor,"propose",side_effect=self.model), patch.object(generation,"evaluate",side_effect=score):
            first=generation.resume(state["id"])
            result=generation.repair(state["id"])
        self.assertEqual((first["status"],result["status"]),("numeric_fail","provisional_pass"))
        self.assertEqual(result["model_calls"],2)
        prior=json.loads((generation.RUNS/state["id"]/"repair-1/parent_state.json").read_bytes())
        self.assertEqual(prior["status"],"numeric_fail")
        self.assertEqual(prior["candidate"],first["candidate"])
        candidate=generation.CandidateStore().load(result["candidate"])
        self.assertEqual(candidate.manifest["parent_id"],first["candidate"])
        self.assertEqual([a["status"] for a in result["attempts"]],["numeric_fail","provisional_pass"])

    def test_unknown_response_is_terminal_and_cannot_trigger_repair(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        with patch("agent.model_backends.ChatCompletionsBackend.dispatch",side_effect=TimeoutError("lost")) as send:
            with self.assertRaises(TimeoutError):
                generation.resume(state["id"])
            result=generation.repair(state["id"])
            generation.resume(state["id"])
        self.assertEqual(result["status"],"model_result_unknown")
        self.assertEqual((result["model_calls"],send.call_count),(1,1))

    def test_syntax_failure_does_not_enter_device_evaluation(self):
        state=generation.prepare("add_relu_fp16_v1",replay={
            "entry":"kernel.py","files":[{"path":"kernel.py","content":"def build("}],
            "build_notes":"fixture","reason":"fixture"})
        with patch.object(generation,"evaluate") as device, self.assertRaises(SyntaxError):
            generation.resume(state["id"])
        device.assert_not_called()

    def test_invalid_repair_feedback_keeps_latest_source_and_validated_parent(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        with patch.object(Advisor,"propose",side_effect=self.model),patch.object(
                generation,"evaluate",side_effect=lambda *a,**kw:self.evaluate(*a,status="numeric_fail",**kw)):
            first=generation.resume(state["id"])
        invalid=self.response()
        invalid["files"][0]["content"]="def build("
        def invalid_model(payload,directory,seconds):
            save(directory/"response.json",{"choices":[]})
            return invalid,{}
        with patch.object(Advisor,"propose",side_effect=invalid_model):
            second=generation.repair(state["id"])
        self.assertEqual(second["status"],"failed")
        self.assertNotIn("candidate",second)
        seen=[]
        def corrected(payload,directory,seconds):
            seen.append(payload["previous_result"]["prior_files"])
            return self.model(payload,directory,seconds)
        with patch.object(Advisor,"propose",side_effect=corrected),patch.object(
                generation,"evaluate",side_effect=self.evaluate):
            final=generation.repair(state["id"])
        self.assertEqual(seen,[{"kernel.py":"def build("}])
        self.assertEqual(final["status"],"provisional_pass")
        child=generation.CandidateStore().load(final["candidate"])
        self.assertEqual(child.manifest["parent_id"],first["candidate"])

    def test_truncation_repair_receives_actual_final_tail_and_compact_source_instruction(self):
        state=generation.prepare("add_relu_fp16_v1",config_path=generation.CONFIG)
        raw=json.dumps({"model":generation.read(generation.CONFIG)["model"]["name"],"choices":[{
            "finish_reason":"length","message":{"content":"unfinished discussion"}}],
            "usage":{"total_tokens":8192}}).encode()
        with patch("agent.model_backends.ChatCompletionsBackend.dispatch",return_value=raw):
            with self.assertRaises(ValueError):
                generation.resume(state["id"])
        seen=[]
        def fixed(payload,directory,seconds):
            seen.append(payload["previous_result"])
            return self.model(payload,directory,seconds)
        with patch.object(Advisor,"propose",side_effect=fixed),patch.object(generation,"evaluate",side_effect=self.evaluate):
            result=generation.repair(state["id"])
        self.assertEqual(result["status"],"provisional_pass")
        self.assertEqual(seen[0]["response_diagnostic"]["finish_reason"],"length")
        self.assertEqual(seen[0]["response_diagnostic"]["final_text_tail"],"unfinished discussion")
        self.assertIn("without discussion",seen[0]["instruction"])

    def test_contract_truncation_keeps_budget_feedback_without_replaying_discussion(self):
        state = generation.prepare("residual_rmsnorm_v1", config_path=generation.CONTRACT_CONFIG)
        cfg = generation.read(generation.CONTRACT_CONFIG)["model"]
        text = "Potential issue: repeated discussion. " * 60
        response = json.dumps({"model": cfg["name"], "choices": [
            {"finish_reason": "length", "message": {"content": text}}],
            "usage": {"total_tokens": 18000, "completion_tokens": 16384}}).encode()
        with patch("agent.model_backends.ChatCompletionsBackend.dispatch", return_value=response):
            with self.assertRaises(ValueError):
                generation.resume(state["id"])
        with patch.object(generation_flow, "execute"):
            generation.repair(state["id"])
        run = generation.RUNS / state["id"]
        feedback = generation.read(run / "repair-1/prompt.json")["previous_result"]
        diagnostic = feedback["response_diagnostic"]
        self.assertEqual(diagnostic["finish_reason"], "length")
        self.assertEqual(diagnostic["final_text_chars"], len(text))
        self.assertNotIn("final_text_tail", diagnostic)
        self.assertEqual(diagnostic["usage"]["completion_tokens"], 16384)
        self.assertIn("exhausted its output budget", feedback["instruction"])
        self.assertEqual((run / "response.json").read_bytes(), response)

    def test_evaluator_binding_error_does_not_spend_a_model_repair(self):
        with patch.object(Advisor, "propose", side_effect=self.model) as model, patch.object(
                generation, "evaluate",
                side_effect=generation.EvaluationBindingError("evaluation inputs differ")):
            result = generation.run_bounded("add_relu_fp16_v1", config_path=generation.CONFIG)
        self.assertEqual(result["status"], "validation_unknown")
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(model.call_count, 1)
        self.assertTrue(result["candidate"])
