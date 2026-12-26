import base64
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import source_campaign as campaign
from agent import source_scoring as scoring
from optimization.isolation import IMAGE
from runner.device_package import checked_graph
from runner.process import save


class CampaignTests(unittest.TestCase):
    def test_strategy_campaign_hides_stop_while_patch_is_available(self):
        payload = {
            "allowed_actions": ["stop", "patch", "profile"],
            "candidates": {"parent": {"allowed_actions": ["stop", "patch", "profile"]}},
            "evidence_ids": ["parent-evidence"],
            "evidence_owners": {"parent-evidence": ["parent"]},
            "shape_ids": ["D04"],
            "strategy_space": {"strategies": [{
                "id": "rs.wave_tree", "mechanism": "parallelism",
                "allowed_axes": ["reduction_structure"],
                "available_shape_ids": ["D04"],
            }]},
        }
        branches = campaign.decision_schema(payload)["anyOf"]
        actions = [branch["properties"]["action"]["enum"] for branch in branches]
        self.assertIn(["patch"], actions)
        self.assertNotIn(["stop"], actions)

    def test_strategy_campaign_restores_stop_after_patch_budget(self):
        payload = {
            "allowed_actions": ["stop"],
            "candidates": {"parent": {"allowed_actions": ["stop"]}},
            "evidence_ids": ["parent-evidence"],
            "evidence_owners": {"parent-evidence": ["parent"]},
            "shape_ids": ["D04"],
            "strategy_space": {"strategies": [{
                "id": "rs.wave_tree", "mechanism": "parallelism",
                "allowed_axes": ["reduction_structure"],
                "available_shape_ids": ["D04"],
            }]},
        }
        branches = campaign.decision_schema(payload)["anyOf"]
        self.assertEqual(branches[0]["properties"]["action"]["enum"], ["stop"])

    def test_strategy_space_schema_and_runtime_gate(self):
        payload = {
            "allowed_actions": ["patch"],
            "candidates": {"parent": {"allowed_actions": ["patch"]}},
            "evidence_ids": ["parent-evidence"],
            "evidence_owners": {"parent-evidence": ["parent"]},
            "shape_ids": ["D04"],
            "hardware_context": {"status": "unknown"},
            "strategy_space": {
                "strategies": [{
                    "id": "ln.cache_reuse", "mechanism": "memory_supply",
                    "allowed_axes": ["reduction_structure"],
                    "available_shape_ids": ["D04"],
                }]
            },
        }
        branch = campaign.decision_schema(payload)["anyOf"][0]
        self.assertEqual(branch["properties"]["strategy_id"]["const"], "ln.cache_reuse")
        self.assertEqual(branch["properties"]["mechanism"]["const"], "memory_supply")
        self.assertEqual(branch["properties"]["route"]["const"], "memory_supply")
        decision = {
            "action": "patch", "parent_id": "parent", "reason": "reuse one row load",
            "evidence_ids": ["parent-evidence"], "comparison_evidence_ids": [],
            "strategy_id": "ln.cache_reuse", "shape_ids": ["D04"],
            "mechanism": "memory_supply",
            "hardware_plan": {"single_change": {"axis": "reduction_structure"}},
        }
        self.assertEqual(campaign.validate(decision, payload), ("patch", "parent"))
        decision["strategy_id"] = "unregistered"
        with self.assertRaisesRegex(ValueError, "registered"):
            campaign.validate(decision, payload)

    def test_image_switch_is_rejected_before_resuming_or_qualifying(self):
        from optimization import qualification as q
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "trial"
            folder.mkdir()
            for spec in ({}, {"scoring_image":"sha256:" + "a" * 64}):
                save(folder / "campaign.json", {"spec":spec})
                with patch.object(campaign, "CAMPAIGNS", root), \
                     patch("optimization.isolation.IMAGE", "sha256:" + "b" * 64):
                    with self.assertRaisesRegex(ValueError, "scoring image"):
                        campaign.resume("trial")
                with patch.object(q, "location", return_value=folder), \
                     patch.object(q, "IMAGE", "sha256:" + "b" * 64):
                    with self.assertRaisesRegex(ValueError, "qualification image"):
                        q.freeze("trial", "child")

    def test_target_compares_all_registered_graphs(self):
        target = {"shape_id": "D05", "key": "128x2048x512"}
        base = {"128x2048x512": "a", "tail": "b"}
        for trial, hit, unexpected, match in [
                (base, False, [], False),
                ({**base, "128x2048x512": "c"}, True, [], True),
                ({**base, "tail": "c"}, False, ["tail"], False),
                (dict.fromkeys(base, "c"), True, ["tail"], False)]:
            with self.subTest(trial=trial):
                result = scoring.target_scope(target, base, trial)
                self.assertEqual((result["target_changed"], result["unexpected"], result["matches"]),
                                 (hit, unexpected, match))
        for trial in ({"tail": "b"}, {**base, "extra": "c"}):
            with self.assertRaises(ValueError):
                scoring.target_scope(target, base, trial)

    def test_target_failure_skips_pairs_and_target_success_pairs_only_d05(self):
        from types import SimpleNamespace
        target = {"shape_id": "D05", "key": "128x2048x512"}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            report = work/"report.json"
            config = work/"config.json"
            save(report, {"plan": {}})
            save(config, {"protocol": {"max_relative_iqr": 0.1, "min_gain_floor": 0.03,
                                       "max_shape_regression": 0.05, "confirmation_runs": 2}})
            base = {"128x2048x512": "a", "tail": "b"}
            for trial in ({"128x2048x512": "c", "tail": "d"}, {**base, "128x2048x512": "c"}):
                state = {"task": "test", "baseline": "a", "best": "a", "used": {"pair": 0},
                         "spec": {"baseline": campaign.ref(report), "config": campaign.ref(config),
                                  "target_shape": target, "mode": "F2", "limits": {"pair": 4}},
                         "candidates": {"a": {"valid": True}}}
                item = {"child": "b", "candidate_id": "a", "manifest": "m"}
                bundle = SimpleNamespace(manifest_sha256="m", manifest={"parent_id":"a", "files":{}})
                change = {"equivalent_to": None, "parent_id":"a", "comparison_id":"a", "shapes":2,
                          "changed_shapes": list(trial), "target_scope":scoring.target_scope(target, base, trial)}
                passed = {"status":"provisional_pass", "compile":{"status":"passed"}, "correctness":{"status":"provisional_pass"}}
                def fake_pair(s, w, label, parent, child, slot, shape=None):
                    self.assertEqual(shape, "D05")
                    gain = 1.0 if parent == child else 2.0
                    return {}, {"shapes":{"D05":{"speedup":gain}}, "geomean_speedup":gain,
                                "worst_time_regression":0, "max_relative_iqr":0}
                with patch.object(scoring.CandidateStore,"load",return_value=bundle), \
                     patch.object(scoring,"device_change",return_value=change), \
                     patch.object(scoring,"stage",return_value=(report,passed)) as stage, \
                     patch.object(scoring,"pair",side_effect=fake_pair) as paired:
                    scoring.assess(state,work,item,0,lambda:None)
                self.assertIn("--check-only",stage.call_args.args[4])
                ok = change["target_scope"]["matches"]
                self.assertEqual(paired.call_count, 4 if ok else 0)
                self.assertEqual(state["best"], "b" if ok else "a")
                self.assertEqual(state["candidates"]["b"]["outcome"], "confirmed" if ok else "target_scope_mismatch")
                if ok:
                    state["spec"].update(shape_spec={"version": "thesis-dev-v2-shapes"}, target_speedup=1.5)
                    state.update(best="a", shape_ids=["D05", "other"], used={"pair": 0})
                    with patch.object(scoring.CandidateStore,"load",return_value=bundle), \
                         patch.object(scoring,"device_change",return_value=change), \
                         patch.object(scoring,"stage",return_value=(report,passed)), \
                         patch.object(scoring,"pair",side_effect=fake_pair):
                        scoring.assess(state, work, {"child":"b","candidate_id":"a","manifest":"m"}, 0, lambda:None)
                    self.assertEqual(state["best"], "a")
                    self.assertEqual(state["candidates"]["b"]["outcome"], "confirmed_target_only")

    def test_restart_uses_the_bound_skill_and_checks_other_inputs(self):
        from contextlib import ExitStack
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            root = Path(tmp)
            baseline = root / "report.json"
            save(baseline, {"source_candidate_id": "parent", "source_manifest_sha256": "m", "task_hash": "t"})
            base = json.loads(baseline.read_bytes())
            bundle = SimpleNamespace(id="parent", manifest_sha256="m", manifest={"files": {}})
            mocks.enter_context(patch.object(campaign, "CAMPAIGNS", root / "campaigns"))
            mocks.enter_context(patch.object(campaign, "evaluation_report", return_value=(baseline, base, "")))
            mocks.enter_context(patch.object(campaign, "observation_task", return_value=(SimpleNamespace(key="softmax_v1"), [])))
            mocks.enter_context(patch.object(campaign.CandidateStore, "load", return_value=bundle))
            with patch.object(campaign, "operator_prior", return_value={"guidance": "original"}):
                original = campaign.start("trial", baseline=baseline, operator_skill=True)
            with patch.object(campaign, "operator_prior", return_value={"guidance": "revised"}):
                self.assertEqual(campaign.start("trial", baseline=baseline, operator_skill=True), original)
                fresh = campaign.start("new", baseline=baseline, operator_skill=True)
                self.assertEqual(fresh["spec"]["operator_skill"]["guidance"], "revised")
                for changed in ({"operator_skill": False}, {"operator_skill": True, "model_seed": 9}):
                    with self.assertRaisesRegex(ValueError, "different inputs"):
                        campaign.start("trial", baseline=baseline, **changed)
                campaign.start("off", baseline=baseline)
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    campaign.start("off", baseline=baseline, operator_skill=True)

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
        targeted = {**good, "shapes":{"S01":{"speedup":1.0},"L04":{"speedup":2.0}},
                    "geomean_speedup":1.414}
        self.assertEqual(decision(gates,targeted,[targeted,targeted],policy,target_speedup=1.5),
                         "screen_failed")
        all_good = {**targeted,"shapes":{"S01":{"speedup":1.6},"L04":{"speedup":2.0}},
                    "geomean_speedup":1.789}
        self.assertEqual(decision(gates,all_good,[all_good,targeted],policy,target_speedup=1.5),
                         "confirmation_failed")
        self.assertEqual(decision(gates,all_good,[all_good,all_good],policy,target_speedup=1.5),
                         "confirmed_development")
        gates[0]["stable"] = False
        self.assertEqual(decision(gates,good,[good,good],policy),"unstable_self_control")

    def test_full_qualification_keeps_failure_after_collecting_all_windows(self):
        from optimization import qualification as q
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "source.json"
            save(report, {})
            image = q.IMAGE
            device = {"pci_bus_id":"0000:86:00.0"}
            policy = {"confirmation_runs":2,"max_relative_iqr":.1,"max_shape_regression":.1,
                      "min_gain_floor":.03}
            manifest = {
                "baseline":"a","child":"b","candidates":{"a":{"evaluation":q.receipt(report)}},
                "cpu_affinity":[16],"protocol":policy,"wall_seconds":1800,
                "device":device,"image":image,"task_hash":"task","timing_protocol":"timing",
                "shapes":["S01","L04"],"controls":2,"confirmations":2,"target_speedup":1.5,
            }
            labels = []
            def pair(state, folder, label, base, child, slot):
                labels.append(label)
                p = root / (label + ".json")
                save(p, {"cpu_affinity":[16],"scoring_image":image,"task_hash":"task",
                         "timing_protocol_id":"timing","full_shape_ids":["S01","L04"],
                         "device":device,"input_reports":[{"source_candidate_id":base},
                                                         {"source_candidate_id":child}]})
                gain = 1.0 if base == child or label == "screen" else 2.0
                summary = {"shapes":{k:{"speedup":gain} for k in ("S01","L04")},
                           "geomean_speedup":gain,"worst_time_regression":0,"max_relative_iqr":.01}
                return q.receipt(p), summary
            with patch.object(q, "ROOT", root), patch.object(q, "freeze", return_value=manifest), \
                 patch.object(q, "pair", side_effect=pair):
                _, result = q.run("campaign", "b", complete_windows=True)
            self.assertEqual(labels, ["control-1","control-2","screen","confirm-1","confirm-2"])
            self.assertEqual(result["status"], "screen_failed")
            self.assertEqual(result["selected"], "a")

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
                 "spec":{"limits":{"wall":20,"model":1,"patch":1},"scoring_image":IMAGE},"used":{"model":0,"patch":0},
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
                state = {"id":"recover","spec":{"limits":campaign.LIMITS,"config":campaign.ref(config),"scoring_image":IMAGE},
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
            baseline={"plan":{"block":256,"threads":128},"shape_spec":"configs/thesis_dev_v2_shapes.json"}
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
                    scoring,"score",return_value=(result,{"status":"provisional_pass"})) as score:
                scoring.stage(state,root/"work","evaluation","runner.evaluate",
                              ["--block","128","--threads","64"],["candidate"],0)
            self.assertEqual(seen,[{"block":128,"threads":64}])
            self.assertEqual(score.call_args.args[2][-2:], ["--shape-spec", baseline["shape_spec"]])
            self.assertEqual(json.loads(source.read_bytes()),baseline)


class LaunchComparisonTests(unittest.TestCase):
    def test_multi_kernel_order_and_absent_shape(self):
        def graph(*blocks):
            calls = [{"grid": [8, 1, 1], "block": [b, 1, 1], "shared": s, "binary": 0}
                     for b, s in blocks]
            return {"graph": {"calls": calls}}

        before = {"8x512": graph((64, 4), (128, 8))}
        after = {"8x512": graph((256, 0)), "1x128": graph((64, 0))}
        actual = scoring.launch_comparison({"changed_shapes": ["8x512", "1x128"]},
                                           before, after, {"8x512": {"D02", "D01"}})
        self.assertEqual(actual["8x512"]["shape_ids"], ["D01", "D02"])
        self.assertEqual([c["block"][0] for c in actual["8x512"]["comparison"]], [64, 128])
        self.assertEqual(actual["8x512"]["candidate"], [{"grid": [8, 1, 1], "block": [256, 1, 1], "shared": 0}])
        self.assertIsNone(actual["1x128"]["comparison"])
        self.assertEqual(actual["1x128"]["shape_ids"], [])

    def test_no_changed_shape_yields_empty_comparison(self):
        self.assertEqual(scoring.launch_comparison({"changed_shapes": []}, {}, {}, {}), {})

    def test_region_error_exposes_only_the_named_variable(self):
        from agent.source_repair_feedback import compiler_failure
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "process.log"
            log.write_text("RuntimeError: Immutable variable `acc` is used outside its defining region!")
            result = compiler_failure(log, {}, version="v2")
            self.assertEqual((result["category"], result["variable"]), ("value_outside_region", "acc"))
            self.assertNotIn("variable", compiler_failure(log, {}, version="v1"))
            log.write_text("RuntimeError: Immutable variable `acc, extra text` is used outside its defining region!")
            self.assertNotIn("variable", compiler_failure(log, {}, version="v2"))

    def test_nested_parallel_semantic_diagnostic(self):
        from agent.source_repair_feedback import compiler_failure
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "process.log"
            log.write_text("ValueError: [Tilelang Semantic Check] Nested parallel loops are not allowed. Please check your loop structure.")
            diag = compiler_failure(log, {}, version="v2")
            self.assertEqual(diag["category"], "nested_parallel_loops")
            self.assertIn("one T.Parallel", diag["cause"])
            self.assertEqual(compiler_failure(log, {}, version="v1")["category"], "ValueError")
