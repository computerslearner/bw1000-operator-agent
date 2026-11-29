import base64
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import source_campaign as campaign
from agent import source_scoring as scoring
from runner.device_package import checked_graph
from runner.process import save


class CampaignTests(unittest.TestCase):
    def test_qualification_rejects_unstable_controls_and_checks_each_confirmation(self):
        from optimization.qualification import decision
        policy = {"confirmation_runs":2,"max_relative_iqr":0.1,"max_shape_regression":0.1}
        gates = [{"stable":True,"min_gain":gain} for gain in (0.03,0.08)]
        good = {"geomean_speedup":1.1,"worst_time_regression":0.0,"max_relative_iqr":0.02}
        marginal = {**good,"geomean_speedup":1.07}
        self.assertEqual(decision(gates,marginal,[],policy),"screen_failed")
        self.assertEqual(decision(gates,good,[good],policy),"needs_confirmation")
        self.assertEqual(decision(gates,good,[good,marginal],policy),"confirmation_failed")
        self.assertEqual(decision(gates,good,[good,good],policy),"confirmed_development")
        gates[0]["stable"] = False
        self.assertEqual(decision(gates,good,[good,good],policy),"unstable_self_control")

    def test_source_and_measurements_bind_to_parent_and_shape(self):
        view = {"allowed_actions":["patch","profile"],"shape_ids":["S2"],
                "candidates":{"a":{"valid":True},"b":{"valid":False}},
                "evidence_ids":["pa","sb"],"evidence_owners":{"pa":["a"],"sb":["b"]}}
        action = {"action":"patch","parent_id":"b","reason":"repair","evidence_ids":["pa","sb"]}
        with self.assertRaisesRegex(ValueError,"other versions"):
            campaign.validate(action,view)
        self.assertEqual(campaign.validate({**action,"comparison_evidence_ids":["pa"]},view),("patch","b"))
        for cid,shape in (("b","S2"),("a","S9")):
            with self.assertRaisesRegex(ValueError,"development shape"):
                campaign.validate({**action,"action":"profile","shape_id":shape,"parent_id":cid},view)

    def test_identical_child_on_later_turn_spends_no_device_budget(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch_file = root/"proposal.diff"
            patch_file.write_text("diff")
            child = SimpleNamespace(id="b",manifest={"files":{"k.py":"hash"}})
            state = {"history":[],"candidates":{"b":{"files":child.manifest["files"],"introduced_by":str(root/"1")}}}
            decision = {"kind":"patch","child":"b","candidate_id":"a","patch":campaign.ref(patch_file)}
            with patch.object(campaign.CandidateStore,"load",return_value=child):
                campaign.perform(state,root/"2",decision)
            self.assertEqual(state["history"][-1]["kind"],"duplicate")

    def test_action_schema_excludes_equivalent_candidates_from_measurements(self):
        view = {"evidence_ids":["source:a"],"shape_ids":["S1"],"allowed_actions":["stop","remeasure"],
                "candidates":{"a":{"allowed_actions":["stop","remeasure"]},"b":{"allowed_actions":["stop"]}}}
        branches = campaign.decision_schema(view)["anyOf"]
        self.assertEqual(branches[1]["properties"]["parent_id"]["enum"],["a"])
        self.assertEqual(branches[1]["properties"]["shape_id"]["enum"],["S1"])

    def test_equivalent_packages_run_correctness_without_pairing(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            report = work/"report.json"
            save(report,{"plan":{"block":256,"threads":128}})
            state = {"task":"test","baseline":"a","spec":{"baseline":campaign.ref(report)},
                     "candidates":{"a":{"valid":True}}}
            item = {"child":"b","candidate_id":"a","manifest":"m"}
            bundle = SimpleNamespace(manifest_sha256="m",manifest={"parent_id":"a","files":{}})
            change = {"equivalent_to":"a","parent_id":"a","comparison_id":"a","shapes":8,"changed_shapes":[]}
            passed = {"status":"provisional_pass","compile":{"status":"passed"},
                      "correctness":{"status":"provisional_pass"}}
            with patch.object(scoring.CandidateStore,"load",return_value=bundle), \
                    patch.object(scoring,"device_change",return_value=change), \
                    patch.object(scoring,"stage",return_value=(report,passed)) as evaluate, \
                    patch.object(scoring,"pair",side_effect=AssertionError("equivalent code paired")):
                event = scoring.assess(state,work,item,0,lambda:None)
            self.assertIn("--check-only",evaluate.call_args.args[4])
            self.assertTrue(state["candidates"]["b"]["valid"])
            self.assertEqual(event["visible"]["outcome"],"equivalent_device_code")

    def test_duplicate_source_keeps_patch_budget_and_charges_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"test"
            folder.mkdir()
            save(folder/"campaign.json",{"id":"test","status":"ready","started":time.time(),
                 "spec":{"limits":{"wall":20,"model":1,"patch":1}},"used":{"model":0,"patch":0},
                 "turns":[],"pending":None,"history":[]})
            item = {"kind":"patch","duplicate_of":"seen"}
            with patch.object(campaign,"CAMPAIGNS",Path(tmp)),patch.object(campaign,"ask",return_value=item), \
                    patch.object(campaign,"perform"):
                state = campaign.resume("test")
            self.assertEqual(state["used"],{"model":1,"patch":0})

    def test_feedback_levels_limit_device_actions(self):
        state = {"spec":{"mode":"F0","limits":campaign.LIMITS},"used":{"patch":0,"profile":0,"pair":0},
                 "candidates":{"a":{"valid":True}}}
        for mode in ("F0","F1","F2","F3"):
            state["spec"]["mode"] = mode
            allowed = campaign.allowed(state)
            self.assertEqual("profile" in allowed,mode in ("F2","F3"))
            self.assertEqual("remeasure" in allowed,mode != "F0")

    def test_model_recovery_does_not_redispatch_or_charge_again(self):
        for published in (True,False):
            with self.subTest(published=published), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/"recover"
                work = folder/"1"
                work.mkdir(parents=True)
                config = folder/"config.json"
                model = {"name":"fixture","max_tokens":30,"temperature":0,"timeout_seconds":1}
                save(config,{"model":model})
                state = {"id":"recover","spec":{"limits":campaign.LIMITS,"config":campaign.ref(config)},
                         "status":"ready","started":time.time(),"used":{"model":1},"turns":[{"number":1}],
                         "pending":"model","history":[]}
                save(folder/"campaign.json",state)
                payload = {"allowed_actions":["stop"],"candidates":{"a":{"valid":True}},"evidence_ids":["e"]}
                advisor = campaign.Advisor(model,system=campaign.SYSTEM)
                save(work/"request.json",advisor.request_data(payload))
                if published:
                    decision = {"action":"stop","parent_id":"a","evidence_ids":["e"],"reason":"done"}
                    save(work/"response.json",{"model":"fixture","choices":[{"finish_reason":"stop",
                         "message":{"content":json.dumps(decision)}}],"usage":{"total_tokens":9}})
                with patch.object(campaign,"CAMPAIGNS",Path(tmp)),patch.object(campaign,"context",return_value=payload), \
                        patch.object(campaign.Advisor,"propose",side_effect=AssertionError("redispatched")):
                    result = campaign.resume("recover")
                    self.assertEqual(result["used"]["model"],1)
                    self.assertEqual(result["reason"],"done" if published else "model_result_unknown")
                    self.assertEqual(campaign.resume("recover"),result)

    def test_promotion_requires_noise_floor_and_two_confirmations(self):
        protocol = {"min_gain_floor":0.03,"max_shape_regression":0.1,"max_relative_iqr":0.1}
        row = {"shapes":{"S":{"speedup":1.02}},"geomean_speedup":1.08,
               "max_relative_iqr":0.02,"worst_time_regression":0.01}
        gate = scoring.noise_gate(row,protocol)
        self.assertAlmostEqual(gate["min_gain"],0.06)
        self.assertTrue(scoring.qualifies(row,gate,protocol))
        for key,value in (("geomean_speedup",1.01),("worst_time_regression",0.11),("max_relative_iqr",0.2)):
            self.assertFalse(scoring.qualifies({**row,key:value},gate,protocol))
        self.assertFalse(scoring.qualifies(row,dict(gate,stable=False),protocol))

    def test_confirmation_budget_and_promotion_state(self):
        from types import SimpleNamespace
        for budget,expected in ((2,"pending_confirmation"),(3,"pending_confirmation"),(4,"confirmed")):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                base = root/"base.json"
                save(base,{"plan":{"block":256,"threads":128}})
                cfg = root/"config.json"
                save(cfg,{"protocol":{"min_gain_floor":0.03,"confirmation_runs":2,
                                      "max_relative_iqr":0.1,"max_shape_regression":0.1}})
                state = {"task":"t","baseline":"a","best":"a","used":{"pair":0},"candidates":{},
                         "spec":{"baseline":campaign.ref(base),"config":campaign.ref(cfg),"mode":"F0","limits":{"pair":budget}}}
                item = {"candidate_id":"a","child":"b","manifest":"m"}
                child = SimpleNamespace(manifest_sha256="m",manifest={"parent_id":"a","files":{}})
                passed = {"status":"provisional_pass","compile":{"status":"passed"},
                          "correctness":{"status":"provisional_pass"}}
                pairs = []
                def paired(s,work,label,*args):
                    pairs.append(label)
                    return campaign.ref(base),{"geomean_speedup":1.2,"shapes":{"x":{"speedup":1.0}},
                                               "worst_time_regression":0.0,"max_relative_iqr":0.01}
                with patch.object(scoring,"device_change",return_value={"equivalent_to":None,"parent_id":"a","comparison_id":"a","shapes":1,"changed_shapes":["x"]}), patch.object(scoring.CandidateStore,"load",return_value=child), \
                        patch.object(scoring,"stage",return_value=(base,passed)),patch.object(scoring,"pair",side_effect=paired):
                    event = scoring.assess(state,root,item,1,lambda:None)
                self.assertEqual(state["candidates"]["b"]["outcome"],expected)
                self.assertEqual(state["best"],"b" if budget==4 else "a")
                self.assertEqual(len(pairs),budget)
                self.assertNotIn("paired_timing",event["visible"])

    def test_device_package_excludes_host_binary_and_invalid_launch(self):
        raw = bytearray(64)
        raw[:6] = b"\x7fELF\x02\x01"
        raw[18:20] = (224).to_bytes(2,"little")
        call = {"symbol":"dev","binary":0,"args":[0,1],"grid":[1,1,1],"block":[64,1,1],"shared":0}
        graph = {"binaries":[base64.b64encode(raw).decode()],"calls":[call],"workspace":[]}
        self.assertEqual(checked_graph(graph,2),[raw])
        for changed in ({"args":[2]},{"block":[512,512,1]},{"symbol":"../entry"}):
            with self.assertRaises(ValueError):
                checked_graph({**graph,"calls":[{**call,**changed}]},2)
        with self.assertRaises(ValueError):
            checked_graph({**graph,"binaries":["AAAA"]},2)


class ScoringExecutionPlanTests(unittest.TestCase):
    def test_requested_plan_drives_package_compilation_without_changing_bound_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            baseline={"plan":{"block":256,"threads":128}}
            source=root/"baseline.json";save(source,baseline)
            package=root/"package.json";save(package,{})
            result=root/"report.json";save(result,{"status":"provisional_pass"})
            state={"spec":{"baseline":scoring.receipt(source),"limits":{"wall":60}},"started":time.time()}
            seen=[]
            def compile(work,candidate,context,*unused):
                seen.append(context["plan"])
                return package
            with patch.object(scoring.CandidateStore,"load",return_value=object()),patch.object(
                    scoring,"compile_package",side_effect=compile),patch.object(
                    scoring,"score",return_value=(result,{"status":"provisional_pass"})):
                scoring.stage(state,root/"work","evaluation","runner.evaluate",
                              ["--block","128","--threads","64"],["candidate"],0)
            self.assertEqual(seen,[{"block":128,"threads":64}])
            self.assertEqual(json.loads(source.read_bytes()),baseline)
