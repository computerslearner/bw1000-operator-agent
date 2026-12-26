import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import source_campaign as campaign, source_scoring as scoring
from optimization.isolation import IMAGE
from runner.process import save


class RepairFeedbackTests(unittest.TestCase):
    def test_pinned_wave_primitive_arity_is_actionable_without_raw_trace(self):
        from agent.source_repair_feedback import compiler_failure
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "compiler.log"
            for op in ("max", "sum"):
                log.write_text('File "/candidate/generated.py", line 57\n'
                               f'TypeError: warp_reduce_{op}() takes 1 positional argument but 2 were given\n'
                               'private compiler context')
                feedback = compiler_failure(log, {"generated.py":"digest"}, version="v2")
                self.assertEqual(feedback["category"], "wave_reduce_arity")
                self.assertIn(f"T.warp_reduce_{op}(value)", feedback["cause"])
                self.assertEqual(feedback["source"], {"file":"generated.py","line":57})
                self.assertNotIn("private", json.dumps(feedback))
                self.assertEqual(compiler_failure(log, {"generated.py":"digest"})["category"], "TypeError")

    def test_softmax_public_examples_are_bounded_and_exclude_input_material(self):
        from agent.source_repair_feedback import softmax_failure_examples
        ids = ["S01", "S02", "M04", "L04"]
        cases = [
            {"shape_id":s, "pattern":p, "status":"numeric_fail", "bad_element_count":3,
             "max_abs_error":.1, "reference_at_worst":.1, "candidate_at_worst":0,
             "softmax_rows":{"passed":False,"max_row_error":1,"limit":.0009765625,"secret":42},
             "seed":"private-seed", "inputs":[99], "file":"/private/input.pt"}
            for s,p in zip(ids,["uniform","zeros","tail_probe","alternating_peak"])
        ]
        cases.append({**cases[0],"shape_id":"HIDDEN"})
        report = {"task_key":"softmax_v1","shape_spec":"configs/thesis_dev_v2_shapes.json",
                  "correctness":{"cases":cases}}
        result = softmax_failure_examples(report, ids)
        self.assertEqual([r["shape_id"] for r in result], ["L04","M04","S02","S01"])
        self.assertEqual(result[0]["candidate_at_worst"], 0)
        self.assertEqual(result[0]["row_probability"]["max_row_error"], 1)
        encoded = json.dumps(result, allow_nan=False)
        for private in ("private", "seed", "inputs", "file", "secret", "HIDDEN"):
            self.assertNotIn(private, encoded)
        cases[0]["candidate_at_worst"] = float("nan")
        result = softmax_failure_examples(report, ids)
        self.assertNotIn("candidate_at_worst", result[-1])
        for changed in ({"task_key":"rmsnorm_v1"}, {"shape_spec":None}):
            self.assertEqual(softmax_failure_examples({**report,**changed}, ids), [])

    def test_opt_in_is_frozen_and_does_not_change_initial_request(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as mocks:
            root = Path(temporary)
            baseline = root / "report.json"
            base = {"source_candidate_id": "parent", "source_manifest_sha256": "m", "task_hash": "t"}
            save(baseline, base)
            bundle = SimpleNamespace(id="parent", manifest_sha256="m", manifest={"files": {}}, files={})
            mocks.enter_context(patch.object(campaign, "CAMPAIGNS", root / "campaigns"))
            mocks.enter_context(patch.object(campaign, "evaluation_report", return_value=(baseline, base, "")))
            mocks.enter_context(patch.object(campaign, "observation_task", return_value=(SimpleNamespace(key="softmax_v1"), [])))
            mocks.enter_context(patch.object(campaign.CandidateStore, "load", return_value=bundle))
            mocks.enter_context(patch.object(campaign, "operator_prior", return_value={"guidance":"frozen"}))
            mocks.enter_context(patch.object(campaign, "proposal_context", side_effect=lambda *a, **k: ({"requested_action":"patch"}, {"source:generated.py"})))
            for skill in (False, True):
                args = dict(baseline=baseline, operator_skill=skill, mode="F0")
                old = campaign.start(f"old-{skill}", **args)
                new = campaign.start(f"new-{skill}", repair_feedback=True, **args)
                self.assertNotIn("repair_feedback", old["spec"])
                self.assertEqual(new, campaign.start(new["id"], repair_feedback=True, **args))
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    campaign.start(old["id"], repair_feedback=True, **args)
                self.assertEqual(campaign.context(new), campaign.context(old))
                self.assertEqual(campaign.decision_schema(campaign.context(new)), campaign.decision_schema(campaign.context(old)))
                for state in (old, new):
                    state["history"].append({"kind":"invalid_decision","visible":"invalid edit"})
                self.assertNotIn("repair_feedback",campaign.context(old))
                view=campaign.context(new)
                self.assertEqual("operator_skill_prior" in view, skill)
                self.assertIn("repair_feedback", view)
                branch=next(b for b in campaign.decision_schema(view)["anyOf"] if b["properties"]["action"]["enum"]==["patch"])
                self.assertIn("comparison_evidence_ids", branch["required"])
                self.assertNotIn("normal_timing", view)
                self.assertNotIn("profile", view)

    def test_rejected_citations_name_foreign_and_owned_ids_without_rewriting(self):
        payload = {"allowed_actions":["patch"],"candidates":{"a":{"source_evidence":"source:a"},"b":{}},
                   "evidence_ids":["source:a","history:1","history:2"],
                   "evidence_owners":{"source:a":["a"],"history:1":["b"],"history:2":[]},
                   "repair_feedback":{"version":1}}
        decision = {"action":"patch","parent_id":"a","evidence_ids":["source:a","history:1"],"reason":"try"}
        with self.assertRaisesRegex(ValueError,"comparison_evidence_ids.*history:1"):
            campaign.validate(decision,payload)
        self.assertNotIn("comparison_evidence_ids",decision)
        with self.assertRaisesRegex(ValueError,"source:a"):
            campaign.validate({**decision,"evidence_ids":["history:1"],"comparison_evidence_ids":["history:1"]},payload)
        self.assertEqual(campaign.validate({**decision,"comparison_evidence_ids":["history:1"]},payload),("patch","a"))
        with self.assertRaisesRegex(ValueError,"history:2"):
            campaign.validate({**decision,"evidence_ids":["source:a","history:2"]},payload)

    def test_failed_evaluation_shows_only_categories_and_known_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root/"base.json"
            save(report,{"plan":{"threads":128}})
            state = {"task":"test","baseline":"a","shape_ids":["D01"],"spec":{"baseline":campaign.ref(report),
                     "mode":"F0","repair_feedback":"v1"},"candidates":{"a":{"valid":True}}}
            item = {"child":"b","candidate_id":"a","manifest":"m"}
            bundle = SimpleNamespace(manifest_sha256="m",manifest={"parent_id":"a","files":{}})
            change = {"equivalent_to":None,"parent_id":"a","comparison_id":"a","shapes":1,"changed_shapes":["1x128"]}
            cases = [{"shape_id":"D01","status":"numeric_fail","reason":"nonfinite_output","case_id":"private-fixture"},
                     {"shape_id":"D01","status":"numeric_fail","bad_element_count":7,"max_abs_error":45678},
                     {"shape_id":"HIDDEN","status":"numeric_fail","reason":"private-case"},
                     {"shape_id":"D01","status":"interface_fail","reason":"old_output_overwritten"}]
            failed={"status":"numeric_fail","stage":"correctness","compile":{"status":"passed"},"error":"private-value",
                    "correctness":{"status":"failed","cases":cases,"seconds":2389471}}
            with patch.object(scoring.CandidateStore,"load",return_value=bundle),patch.object(scoring,"device_change",return_value=change),patch.object(scoring,"stage",return_value=(report,failed)):
                event=scoring.assess(state,root,item,0,lambda:None)
            diagnostic=event["visible"]["evaluation_failure"]
            self.assertEqual(diagnostic["failure_counts"]["D01"],{"nonfinite_output":1,"tolerance_exceeded":1,"old_output_overwritten":1})
            for private in ("private", "HIDDEN", "45678", "2389471"):
                self.assertNotIn(private,json.dumps(diagnostic))

    def test_resume_publishes_the_failing_candidate_and_binds_the_compiler_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"trial"/"1"
            failed = "b"
            log = work/("inspect-"+failed)/"process.log"
            log.parent.mkdir(parents=True)
            log.write_text('File "/candidate/generated.py", line 9, in build\nSyntaxError: private traceback text\n')
            state = {"id":"trial","started":0,"status":"ready","pending":"execute","history":[],
                     "spec":{"limits":{"wall":1,"model":1},"repair_feedback":"v1","scoring_image":IMAGE},
                     "used":{"model":1},"candidates":{"a":{"files":{}},"b":{"files":{"generated.py":"digest"}}},
                     "turns":[{"number":1,"action":{"kind":"patch","candidate_id":"a","child":failed}}]}
            save(root/"trial"/"campaign.json",state)
            error = RuntimeError("container failed, exit 1: "+str(log))
            with patch.object(campaign,"CAMPAIGNS",root),patch.object(campaign,"remaining",return_value=5),patch.object(campaign,"perform",side_effect=error):
                result=campaign.resume("trial")
            history=result["history"][0]
            self.assertEqual(history["candidate_id"],failed)
            self.assertEqual(campaign.checked(history["evidence"]),log)
            self.assertEqual(history["visible"],{"stage":"compile","category":"SyntaxError","source":{"file":"generated.py","line":9}})
            self.assertEqual(result["turns"][0]["error"],str(error))
            self.assertEqual(result["used"],{"model":1})
            self.assertEqual(result["reason"],"model_budget")

    def test_compiler_failure_reports_owned_source_line_and_cause(self):
        from agent.source_repair_feedback import compiler_failure
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            log=root/"process.log"
            log.write_text('File "/candidate/generated.py", line 33, in op\n'
                           'File "/hidden-path/tilelang/reduce_op.py", line 48, in reduce\n'
                           "AttributeError: 'BufferLoad' object has no attribute 'shape'\n"
                           "private seed 1234, timing 17 ms\n")
            info=compiler_failure(log, {"generated.py"})
            self.assertEqual(info["category"],"reduction_buffer_required")
            self.assertEqual(info["source"],{"file":"generated.py","line":33})
            for hidden in ("private","hidden-path","1234","17 ms"):
                self.assertNotIn(hidden,json.dumps(info))


class RepairV2Tests(unittest.TestCase):
    def test_v2_requires_parent_owned_evidence_and_records_procedural_separately(self):
        from agent.source_repair_feedback import citation_binding
        view = {"allowed_actions":["patch"], "candidates":{"a":{"allowed_actions":["patch"]}},
                "evidence_ids":["a1","b1","h"], "evidence_owners":{"a1":["a"],"b1":["b"],"h":[]},
                "repair_feedback":{"version":2}}
        decision = {"action":"patch","parent_id":"a","reason":"modify","evidence_ids":["a1","b1","h","a1"]}
        self.assertEqual(campaign.validate(decision, view), ("patch","a"))
        binding = citation_binding("a", decision["evidence_ids"], view["evidence_owners"])
        self.assertEqual([binding[g][0]["id"] for g in ("parent","comparison","procedural")], ["a1","b1","h"])
        self.assertEqual(len(binding["parent"]), 1)
        for bad in ({"evidence_ids":["h","b1"]},{"evidence_ids":["missing"]},{"comparison_evidence_ids":[]}):
            with self.assertRaises(ValueError):
                campaign.validate({**decision,**bad},view)
        self.assertNotIn("comparison_evidence_ids",campaign.decision_schema(view)["anyOf"][0]["properties"])
        self.assertNotIn("comparison_evidence_ids",campaign.decision_system(view))
        self.assertEqual(campaign.decision_system({}), campaign.SYSTEM)

    def test_compiler_grid_hints_only_for_explicit_device_grid_unpacking(self):
        from agent.source_repair_feedback import grid_binding_hints
        text = ("import tilelang.language as T\n@T.prim_func\ndef device():\n"
                "    with T.Kernel(4, threads=64) as (i, j):\n        pass\n")
        self.assertEqual(grid_binding_hints({"kernel.py": text.encode()})[0]["line"],4)
        for content in (text.replace("4, threads","4, 8, threads"),text.replace("as (i, j)", "as i"),
                        text.replace("@T.prim_func\n",""),text.replace("tilelang.language","other.module")):
            self.assertEqual(grid_binding_hints({"kernel.py": content.encode()}), [])

    def test_version_bound_compiler_feedback_and_edit_matching(self):
        from agent.source_repair_feedback import compiler_failure
        from agent.source_workflow import proposal_patch
        with tempfile.TemporaryDirectory() as temp:
            log=Path(temp)/"log"
            log.write_text('File "/candidate/k.py", line 4\nValueError: not enough values to unpack (expected 2, got 1)\nprivate-data')
            self.assertEqual(compiler_failure(log, {"k.py"})["category"], "ValueError")
            dx=compiler_failure(log, {"k.py"}, version="v2")
            self.assertEqual(dx["category"], "unpack_arity")
            self.assertNotIn("private-data", str(dx))
        prop=dict(action="patch", reason="test", hypothesis="h", expected_observation="e", falsification="f",
                  evidence_ids=["a"], edits=[dict(path="k.py",before="x=1\n",after="x=2\n")])
        with self.assertRaisesRegex(ValueError, r"matched 2.*\[1, 3\]"):
            proposal_patch(prop, {"k.py":b"x=1\ny=2\nx=1\n"}, {"a"}, allow_patch=True, explain_matches=True)
        with self.assertRaisesRegex(ValueError, "matched 0"):
            proposal_patch(prop, {"k.py":b"x=3\n"}, {"a"}, allow_patch=True, explain_matches=True)


class RepairFirstTests(unittest.TestCase):
    def test_repair_first_constrains_schema_validator_and_advances_after_a_valid_child(self):
        import copy
        from agent import source_campaign as c
        state = {"spec":{"repair_first":True,"mode":"F0","limits":{"patch":2,"profile":0,"pair":0}},
                 "used":{"patch":1,"profile":0,"pair":0},"candidates":{"base":{"valid":True},"child":{"valid":False}},
                 "history":[{"kind":"operation_failed","candidate_id":"child","visible":{"stage":"compile"}},
                            {"kind":"invalid_decision","visible":"unmatched edit"}]}
        self.assertEqual(c.repair_target(state),"child")
        self.assertEqual(c.allowed(state),["stop","repair"])
        copy_state = copy.deepcopy(state)
        copy_state["spec"].pop("repair_first")
        self.assertEqual(c.allowed(copy_state), ["stop","patch","repair"])
        state["used"]["patch"]=2
        self.assertEqual(c.allowed(state),["stop"])
        state["used"]["patch"]=1
        state["candidates"]["fixed"]={"valid":True}
        state["history"].append({"kind":"patch_result","candidate_id":"fixed","visible":{"correctness":"passed"}})
        self.assertIsNone(c.repair_target(state))
        self.assertIn("patch",c.allowed(state))

    def test_operational_error_does_not_become_a_source_repair_target(self):
        from agent import source_campaign as c
        state={"spec":{"repair_first":True},"candidates":{"c":{"valid":False}},
               "history":[{"kind":"operation_failed","candidate_id":"c","visible":{"stage":"profile"}}]}
        self.assertIsNone(c.repair_target(state))
