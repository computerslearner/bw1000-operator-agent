"""Policy-level tests for coverage, event-driven replanning and local retention."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent import hip_forge_roles as roles
from agent import hip_forge_schedule as sched
from agent.hip_forge_actions import actions
from agent.hip_forge_arms import split_pool
from agent.hip_forge_generation import digest, save
from agent.hip_forge_protocol import cohort, plan
from optimization.hip_geometry_routing import variant_for
from optimization.hip_safe_baseline import build_safe_portfolio


class MultiStage(unittest.TestCase):
    def setUp(self):
        self.parent = build_safe_portfolio("softmax_v1")
        self.rid = "wide_aligned"
        self.cat = "catalog/cache_mode=two_pass"
        self.menu = [self.cat, "catalog/cache_mode=half_regs", "custom_hip_patch", "slot_patch/core"]
        self.groups = {rid: {"weakest": v, "mechanisms": self.menu[:], "details": [],
                             "implementation": "generated", "visits": 0}
                       for rid, v in [(self.rid, .65), ("decode_short", 2.0), ("tall_narrow", 1.4)]}

    def sample(self, rid=None, **kw):
        return dict(dict(round=1, target=rid or self.rid, parent_id="A", promote=False,
                         action="instantiate_skeleton", mechanism=self.cat, challenge="q",
                         knobs={"vec_width": 8}, graph_key="graph", reasons=["direct_loss"],
                         statuses={"a": "loss"}, source_group="source", attempts=[{"source": "child"}]), **kw)

    def test_one_initial_plan_covers_every_group_once_with_no_patch(self):
        self.assertIn("custom_hip_patch", actions(self.parent, "M2")[self.rid])
        self.assertNotIn("custom_hip_patch", actions(self.parent, "K")[self.rid])
        offered = sched.m2_groups(self.groups, [], stage=1)
        self.assertEqual(set(offered), set(self.groups))
        self.assertTrue(all(all(m.startswith("catalog/") for m in v["mechanisms"]) for v in offered.values()))
        raw = {}
        for i,rid in enumerate(sorted(offered)):
            raw.update({f"rank_{i}": 1, f"choice_{i}": self.cat, f"idea_{i}": "cooperative reads"})
        roles.validate(raw, roles.m2_schema(offered))
        ordered = roles.m2_steps(offered, raw, stage=1)
        self.assertEqual(len(ordered), 3)
        self.assertEqual(ordered[0]["choice"], self.rid + "::" + self.cat)
        self.assertEqual(len({d["choice"].split("::")[0] for d in ordered}), 3)
        self.assertEqual(self.groups[self.rid]["mechanisms"], self.menu)

    def test_gate_expensive_actions_on_events_and_actual_sweep(self):
        h = [self.sample(), self.sample("decode_short", round=2)]
        active = sched.m2_groups(self.groups, h, stage=2)
        self.assertNotIn("decode_short", active)
        self.assertIn("custom_hip_patch", active[self.rid]["mechanisms"])
        self.assertIn("slot_patch/core", active[self.rid]["mechanisms"])
        self.assertTrue(all(x.startswith("catalog/") for x in active["tall_narrow"]["mechanisms"]))
        self.assertEqual(sched.m2_groups({k:dict(v,weakest=2.) for k,v in self.groups.items()}, h, stage=2), {})
        self.assertEqual(active[self.rid]["events"], ["below_reference"])
        self.assertEqual(active["tall_narrow"]["events"], ["below_target"])

    def test_only_actual_promotions_transfer_inside_run(self):
        h = [self.sample("tall_narrow", promote=True, reasons=[], intent="reuse loads",
                         statuses={"a":"gain"}, timing={"a":{"median":1.7}}),
             self.sample(self.rid, round=2, promote=True),
             self.sample("decode_short", round=3, promote=False)]
        notes = sched.m2_experience(h, self.rid)
        self.assertEqual(len(notes),1)
        self.assertEqual(notes[0]["from_group"],"tall_narrow")
        self.assertEqual(notes[0]["hypothesis"],"reuse loads")
        self.assertNotIn("source", str(notes))
        self.assertEqual(sched.m2_experience([],self.rid),[])

    def test_planner_sees_the_measured_gap_first_but_model_ranks_still_decide(self):
        for group in self.groups.values():
            group["details"] = [{"shape": "private", "dims": [7, 33],
                                 "vs_torch": group["weakest"], "us": 10.}]
        groups = sched.m2_groups(self.groups, [], stage=1)
        data = roles.m2_plan_payload(self.parent, groups, [], 1, 14)
        ids = [r["group"] for r in data["groups"]]
        self.assertEqual(ids, [self.rid, "tall_narrow", "decode_short"])
        self.assertNotIn("private", str(data))
        raw = {}
        for i, rid in enumerate(ids):
            raw.update({f"rank_{i}": 3 - i, f"choice_{i}": self.cat, f"idea_{i}": "reduce transfers"})
        self.assertEqual([x["choice"].split("::")[0] for x in roles.m2_steps(groups,raw,stage=1)],
                         ids[::-1])
        blocked = [self.sample(blocked_by=["tall_narrow"], local_gains=["internal"])]
        second = sched.m2_groups(self.groups, blocked, stage=2)
        self.assertEqual(roles.m2_order(second)[0], "tall_narrow")
        self.assertEqual(second["tall_narrow"]["unblocks"], [self.rid])
        for rid in (self.rid, "tall_narrow"):
            after = sched.m2_groups(self.groups, blocked + [self.sample(rid, round=2, promote=True)], stage=2)
            self.assertFalse(after["tall_narrow"]["unblocks"])

    def test_blocker_identifies_the_unresolved_family_without_a_shape_identifier(self):
        from agent.hip_forge_search import blocking_groups
        rows = {"M03":{"status":"unstable"}, "M04":{"status":"flat", "speedups":[1.]*3}}
        failure = dict(promote=False, reasons=["early_cross_branch_not_preserved"], local_gains=["L01"],
                       parent_pair=dict(shapes=rows), early_flags={"M03":{}, "M04":{}})
        self.assertEqual(blocking_groups(self.parent, failure), ["tall_narrow"])
        self.assertFalse(blocking_groups(self.parent, dict(failure, local_gains=[])))

    def test_measured_noisy_slow_group_is_visible_before_the_first_challenge(self):
        for rid, speed, spread in [(self.rid,.45,.007), ("tall_narrow",.91,.08), ("decode_short",2.,.1)]:
            g = self.groups[rid]
            g["weakest"] = speed
            g["details"] = [dict(shape="internal",dims=[16,32],vs_torch=speed,us=8.,wall_iqr=spread)]
        groups = sched.m2_groups(self.groups, [], stage=1)
        rows = roles.m2_plan_payload(self.parent,groups,[],1,14)["groups"]
        self.assertEqual([r["group"] for r in rows], ["tall_narrow",self.rid,"decode_short"])
        self.assertEqual(rows[0]["details"][0]["wall_iqr"],.08)
        self.assertNotIn("internal",str(rows))
        self.assertNotIn("below_target",rows[-1]["events"])
        self.assertNotIn("decode_short",sched.m2_groups(self.groups,[],stage=2))

    def test_replanning_aligns_direct_outcomes_to_geometry_and_surfaces_the_legal_split(self):
        group = self.groups[self.rid]
        group["details"] = [dict(shape=k,dims=[m,32],vs_torch=.8,us=12.)
                            for k,m in [("hidden_z",32),("hidden_a",64)]]
        split = "split/M>=64-r1"
        group.update(split_options={"M>=64-r1":{}}, mechanisms=[self.cat,"custom_hip_patch",split])
        hist = [self.sample(timing={"hidden_a":{"median":1.6},"hidden_z":{"median":.81}},
                            statuses={"hidden_a":"gain","hidden_z":"loss"})]
        groups = sched.m2_groups({self.rid:group},hist,stage=2)
        payload = roles.m2_plan_payload(self.parent,groups,hist,2,6)
        item = payload["groups"][0]
        self.assertEqual(item["recent"][0]["direct"], [[.81,"loss"],[1.6,"gain"]])
        self.assertNotIn("hidden_",str(payload))
        self.assertEqual(item["choices"],[split,self.cat,"custom_hip_patch"])
        self.assertEqual(roles.m2_schema(groups)["properties"]["choice_0"]["enum"],item["choices"])
        data = dict(binding={"regime":self.rid,"mechanism":"custom_hip_patch",
                             "context":{"task_key":"softmax_v1"}},contract={})
        self.assertEqual(roles.m2_coder_payload(data,hist,group)["earlier_same_group"],item["recent"])

    def test_paid_control_watch_survives_change_of_target_until_the_control_changes(self):
        from agent.hip_forge_search import control_watch
        history = [self.sample("decode_short", control_alerts=["a", "b"]),
                   self.sample(round=2, promote=True, confirmed_speed={"a":2.}, control_alerts=["c"]),
                   self.sample("tall_narrow", round=3, control_alerts=["b"])]
        self.assertEqual(control_watch(history), ["b", "c"])
        self.assertEqual(control_watch([]), [])
        self.assertEqual(control_watch(history+[self.sample(round=4, promote=True,
                                                              confirmed_speed={"b":1.9,"c":2.1})]), [])

    def test_reduction_coder_sees_cost_of_inactive_lanes_and_competing_rows(self):
        group = dict(details=[{"dims":[128,256]}, {"dims":[480,2048]}])
        knobs = {"threads_per_row":[64,128], "rows_per_block":[1,2,4], "vec_width":[1,2,8]}
        costs = roles.m2_row_costs(group, knobs)
        self.assertEqual(costs["grid_min"], [[1,128], [2,64], [4,32]])
        self.assertEqual(costs["packet_cost"], [[1,50.,4], [2,25.,2]])
        self.assertNotIn("shape", str(costs))

    def test_last_recheck_is_held_for_terminal_in_m2_only(self):
        from agent.hip_forge_search import run_challenge
        budget = sched.Ledger(sched.Limits(8, 32, 100000, 1000, 100, 100, 120, 300))
        hist = [self.sample(control_alerts=["control"])]
        for arm, used, expected in [("M2",0,1),("M2",1,0),("K",1,1),("F",1,1),("M",1,1)]:
            budget.rechecks = used
            with patch("agent.hip_forge_search.challenge",side_effect=sched.StopBudget("probe")) as run:
                with self.assertRaises(sched.StopBudget):
                    run_challenge(engine=None,current=None,receipt=None,anchor={"wall":{}},trial=None,
                                  context={"arm":arm},history=hist,budget=budget,record={},path=None,
                                  verify=lambda:None,knobs={})
                self.assertEqual(run.call_args.kwargs["rechecks"],expected)
                self.assertEqual(list(run.call_args.kwargs["watch"]),["control"] if not expected else [])

    def test_reduction_can_isolate_accumulation_cost_at_its_own_measured_launch(self):
        parent = build_safe_portfolio("reduce_sum_v1")
        active = "catalog/accum_mode=compensated_fp32"
        alternative = "catalog/accum_mode=fp32"
        knobs = dict(threads_per_row=128,rows_per_block=1,vec_width=2,accum_mode="compensated_fp32")
        good = self.sample(mechanism=active, promote=True, knobs=knobs)
        hist = [good, self.sample(round=2,mechanism=active,knobs=dict(knobs,vec_width=8))]
        group = dict(weakest=1.32,details=[],implementation="compensated_wave_fp32",
                     mechanisms=[active,alternative,"custom_hip_patch"])
        def plan_for(history):
            groups = sched.m2_groups({self.rid:group},history,stage=2)
            return roles.m2_plan_payload(parent,groups,history,2,5)["groups"][0]
        row = plan_for(hist)
        self.assertEqual(row["accumulation_comparison"]["launch"],"2w/1r/2h")
        self.assertEqual(set(row["choices"]), set(group["mechanisms"]))
        self.assertNotIn("accumulation_comparison",plan_for(hist[1:]))
        data = dict(binding=dict(regime=self.rid,mechanism=alternative,context={"task_key":parent.task_key}),
                    knobs={"launch_tuple":["2w/1r/2h","4w/1r/1h"]},parent={"source":"hidden"},contract={})
        req = roles.m2_coder_payload(deepcopy(data),hist,group)
        self.assertEqual(req["evidence"]["same_launch"],"2w/1r/2h")
        data["knobs"]["launch_tuple"].remove("2w/1r/2h")
        self.assertNotIn("same_launch",roles.m2_coder_payload(data,hist,group)["evidence"])

    def test_wave_units_preserve_the_full_reduction_catalog_and_charged_exclusions(self):
        from agent.hip_forge_actions import decode_proposal, proposal_request
        task, mech = "reduce_sum_v1", "catalog/accum_mode=fp32"
        spec, options = proposal_request(task,mech,"t",[],wave_rows=True)
        entries = spec["properties"]["launch_tuple"]["enum"]
        self.assertEqual(len(entries),24)
        expected = {(64,r,v) for r in (1,2,4,8) for v in (1,2,8)}
        expected.update((t,1,v) for t in (128,256,512,1024) for v in (1,2,8))
        fields = ("threads_per_row","rows_per_block","vec_width")
        def row(name):
            return decode_proposal(dict(launch_tuple=name),options)
        self.assertEqual({tuple(row(x)[k] for k in fields) for x in entries},expected)
        self.assertEqual(row("4w/1r/8h")["threads_per_row"],256)
        self.assertEqual(row("1w/4r/8h")["threads_per_row"],64)
        _, other = proposal_request(task,mech,"t",[row("4w/1r/8h")],wave_rows=True)
        self.assertNotIn("4w/1r/8h",other["launch_tuple"])
        self.assertIn("1w/4r/8h",other["launch_tuple"])
        self.assertFalse(proposal_request(task,mech,"t",[])[1])

    def test_unstable_gains_survive_unrelated_promotions_but_not_a_changed_parent(self):
        parent = variant_for(self.parent, self.rid)
        statuses = {"L01":"gain", "L02":"unstable", "M02":"gain", "L04":"flat"}
        h = [self.sample(local_gains=["L01","M02"], statuses=statuses, source_group=parent.source_sha256,
                         group_launch=digest(parent.launch_spec.to_dict())), self.sample("decode_short",round=2,promote=True)]
        note = sched.m2_pending(h,self.rid)
        self.assertEqual(note["round"],1)
        self.assertEqual(note["confirmed"],2)
        self.assertEqual(note["unstable"],1)
        self.assertFalse(split_pool(self.parent, {"candidate_id":"next"}, h))
        self.assertTrue(split_pool(self.parent, {"candidate_id":"next"}, h, rebase=True)[self.rid])
        h[0]["source_group"]="stale"
        self.assertFalse(split_pool(self.parent, {"candidate_id":"next"}, h, rebase=True))
        self.assertIsNone(sched.m2_pending(h+[self.sample(promote=True)],self.rid))

    def test_replanning_uses_one_call_per_batch_and_skips_satisfied_groups(self):
        from agent.hip_forge_search import m2_decision
        ctx = {"model":"test", "arm":"M2"}
        state = {"pending":[], "stage":1, "plans":0}
        offer = dict(groups=self.groups,blocked={},stall_cooldowns={},remaining=14,budget={})
        def planner(*args, **kw):
            out={}
            for i in range(len(kw["spec"]["required"])//3):
                out.update({f"choice_{i}":self.cat, f"idea_{i}":"reduce reads", f"rank_{i}":1})
            return out
        with TemporaryDirectory() as d, patch("agent.hip_forge_search.invoke",side_effect=planner) as invoke:
            history=[]
            for n in range(3):
                dec = m2_decision(None,None,ctx,self.parent,offer,history,Path(d)/str(n),state)
                history.append(self.sample(dec["choice"].split("::")[0],round=n+1))
            self.assertEqual(invoke.call_count,1)
            self.assertEqual(len({r["target"] for r in history}),3)
            response = m2_decision(None,None,ctx,self.parent,offer,history,Path(d)/"next",state)
            self.assertEqual(invoke.call_count,2)
            self.assertEqual(response["stage"],2)
            solved=deepcopy(offer)
            for group in solved["groups"].values():
                group["weakest"]=1.6
            self.assertIsNone(m2_decision(None,None,ctx,self.parent,solved,history,Path(d)/"done",state))
            self.assertEqual(invoke.call_count,2)

    def test_new_panel_matches_frozen_origin_and_budget_without_old_arm_dependencies(self):
        from agent.hip_forge_protocol import allowances
        config = cohort()
        task = config["core"][0]
        placement = config["tasks"][task]
        with TemporaryDirectory() as d, patch("agent.hip_forge_protocol.private_draws", return_value=[1, 2, 3]):
            root = Path(d).resolve() / "independent/repo"
            start = root.parent.parent / "cohort-015d34298/observations/q07" / (task + "-d1-origin")
            ctx = dict(task_key=task, seed=2, index=1, pci=placement["pci"], cohort=digest(config))
            save(start / "result.json", {"context": ctx, "within_budget": True,
                                         "initial": {"origin":"C0", "autonomous":True}})
            output = root.parent / "observations/q07" / (task + "-d1-M2")
            args = dict(index=1, task=task, seed=None, card=placement["card"], mode="body", max_tokens=4096,
                        experiment="search", profile_initial=False, arm="M2", commit="new", start=str(start),
                        safety=str(root.parent.parent / placement["safety"]), out=str(output))
            request = plan(args, root)
            self.assertEqual(request["seed"], 2)
            self.assertEqual(request["allowances"], allowances(config, task))
            for change in ({"arm":"M"}, {"out":str(start.parent / output.name)},
                           {"start":str(start.parent / (task+"-d1-F"))}, {"index":0}):
                with self.assertRaises(ValueError):
                    plan({**args, **change}, root)

    def test_prioritize_full_recheck_for_mixed_gain_or_consistently_fast_unstable(self):
        from agent.hip_forge_promotion import promising
        noisy = {"status":"unstable","gate":.03,"speedups":[1.3,1.4,1.15]}
        rows = {"a":noisy,"b":{"status":"flat"},"other":{"status":"gain"}}
        self.assertTrue(promising(rows, {"a","b"}))
        noisy["speedups"][1] = .97
        self.assertFalse(promising(rows, {"a","b"}))
        rows["b"]["status"] = "gain"
        self.assertTrue(promising(rows, {"a","b"}))

    def test_no_judge_repetition_without_new_measurements_or_cooldown(self):
        from agent.hip_forge_search import m2_decision
        ctx = {"model":"test", "arm":"M2"}
        state = {"pending":[], "stage":2, "plans":1}
        offer = dict(groups={self.rid:self.groups[self.rid]}, blocked={}, stall_cooldowns={}, remaining=10)
        raw = {"choice_0":self.cat, "idea_0":"reduce reads", "rank_0":1}
        history = [self.sample()]
        with TemporaryDirectory() as d, patch("agent.hip_forge_search.invoke", return_value=raw) as invoke:
            m2_decision(None,None,ctx,self.parent,offer,history,Path(d)/"first",state)
            history.append(self.sample(round=2, reasons=["duplicate_device_code"], statuses={}))
            self.assertIsNone(m2_decision(None,None,ctx,self.parent,offer,history,Path(d)/"next",state))
            self.assertEqual(invoke.call_count,1)
            offer["stall_cooldowns"]={self.rid:{"other_mechanism":"repeat_stall"}}
            self.assertIsNotNone(m2_decision(None,None,ctx,self.parent,offer,history,Path(d)/"retry",state))
            self.assertEqual(invoke.call_count,2)

    def test_m2_row_domains_skip_only_attempts_on_current_family(self):
        from agent.hip_forge_actions import proposal_request
        knobs = dict(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="two_pass")
        entry = {"round":1,"attempt":0,"knobs":knobs,"mechanism":self.cat}
        _, options = proposal_request("softmax_v1", self.cat, "next", [], tried=[entry])
        self.assertNotIn("256/1/8",options["launch_tuple"])
        self.assertIn("128/1/8", options["launch_tuple"])
        _, other = proposal_request("softmax_v1", self.menu[1], "next", [], tried=[entry])
        self.assertFalse(other)

    def test_prior_gain_is_a_lead_not_a_replacement_for_the_final_pair(self):
        from agent.hip_forge_search import pending_evidence
        primary = {"a":{"status":"gain"}, "b":{"status":"unstable"}, "c":{"status":"gain"}}
        follow = {"a":{"status":"unstable"}, "b":{"status":"flat"}, "c":{"status":"gain"}}
        result = {"affected":["a","b"], "local_gains":[], "promote":False,
                  "vs-parent_first":{"shapes":primary}, "parent_pair":{"shapes":follow}}
        partial = pending_evidence(result)
        self.assertEqual(partial["vs-parent_first"]["gain"],["a"])
        self.assertEqual(partial["parent_pair"]["gain"],[])
        row = self.sample(local_gains=[], statuses={"a":"unstable","b":"flat"}, partial=partial)
        self.assertEqual(sched.m2_pending([row],self.rid)["round"],1)
        self.assertEqual(row["local_gains"],[])
        self.assertFalse(split_pool(self.parent,{"candidate_id":"A"},[row],rebase=True))
        self.assertFalse(pending_evidence(dict(result,promote=True)))

    def test_scalar_streaming_softmax_cannot_retry_by_changing_only_unused_width(self):
        from agent.hip_forge_actions import proposal_request
        knobs = dict(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode="two_pass")
        entry = {"round":1,"attempt":0,"knobs":knobs,"mechanism":self.cat}
        _, options = proposal_request("softmax_v1", self.cat, "next", [], tried=[entry])
        self.assertNotIn("256/1/1",options["launch_tuple"])

    def test_wide_split_does_not_erase_another_groups_proposals(self):
        from optimization.hip_geometry_routing import group_shapes, split_options, split_portfolio
        p = build_safe_portfolio("reduce_sum_v1")
        states = {"M02":"gain","L01":"gain","L02":"unstable","L04":"unstable"}
        new = split_portfolio(p,split_options(p,self.rid,states)[0],conflict=states)
        mech = "catalog/accum_mode=fp32"
        for rid in ("balanced_aligned",self.rid):
            rows = group_shapes(p)[rid]
            lock = {"context":{"task_key":p.task_key,"arm":"M2"},"regime":rid,"mechanism":mech,
                    "regime_version":roles.proposal_version(rows,p.custom_splits,m2=True)}
            actual = dict(action="instantiate_skeleton",threads_per_row=256,rows_per_block=1,
                          vec_width=8,accum_mode="fp32")
            proposal = roles.proposal_identity(lock,actual)
            history = [self.sample(rid,mechanism=mech,attempts=[{"proposal":proposal}])]
            memory = roles.proposal_memory(new,history,[rid],m2=True)["tried_knobs_by_target"][rid]
            self.assertEqual(bool(memory),rid=="balanced_aligned")
            if memory:
                self.assertEqual(memory[0]["fingerprint"],proposal["fingerprint"])

    def test_reduction_planner_can_choose_measured_fp32_decomposition(self):
        from agent.hip_forge_actions import materialize_action
        p = build_safe_portfolio("reduce_sum_v1")
        mechanism = "catalog/accum_mode=bounded_split_fp32"
        self.assertIn(mechanism,actions(p,"M2")[self.rid])
        for arm in ("M","K","F"):
            self.assertNotIn(mechanism,actions(p,arm)[self.rid])
        lock = dict(regime=self.rid, mechanism=mechanism, source=variant_for(p,self.rid).source_sha256,
                    round=1, parent_bundle="initial")
        proposal = dict(action="instantiate_skeleton", accum_mode="bounded_split_fp32", threads_per_row=128,
                        rows_per_block=1, vec_width=2, steps="two components",risk="rounding",ticket="row")
        v, _ = materialize_action(p, lock, proposal, tag="row", arm="M2", attempt=0)
        self.assertIn("bounded_row",v.hip_source)
        self.assertNotIn("double",v.hip_source)

    def test_bounded_vector_reduction_uses_the_measured_two_independent_sums(self):
        from optimization.hip_forge_reduction import wave_sum
        from optimization.hip_gfx936_library import extract_slots
        params = dict(threads_per_row=128, rows_per_block=1, vec_width=8)
        def materialize(mode):
            return wave_sum(rid=self.rid, turn=1, attempt=0, parent="C0", knobs=dict(params,accum_mode=mode))
        new, old = materialize("bounded_split_fp32"), materialize("compensated_fp32")
        self.assertEqual(new.launch_spec.block,old.launch_spec.block)
        loop = extract_slots(new.hip_source)["REDUCE_MAIN_LOOP"]["body"]
        for term in ("hx + x.x", "hy + x.y", "x.x - (nx - hx)", "x.y - (ny - hy)", "add(pair.x);"):
            self.assertIn(term,loop)
        self.assertIn("merge_wave(TPR / 64)",new.hip_source)
        self.assertNotIn("hx + x.x",old.hip_source)
        self.assertNotIn("double",new.hip_source)

    def test_refine_measured_gemm_with_an_unseen_operand_layout_then_reopen_both(self):
        packed = "catalog/pipeline=kmajor_double_buffer"
        standard = "catalog/pipeline=reg_prefetch"
        menu = [packed, "catalog/pipeline=kmajor_prefetch", standard, "custom_hip_patch"]
        groups = {self.rid: dict(self.groups[self.rid], mechanisms=menu)}
        h = [self.sample(mechanism=packed, promote=True, statuses={"a":"gain"})]
        active = sched.m2_groups(groups, h, stage=2)[self.rid]
        self.assertEqual(active["mechanisms"], [standard, "custom_hip_patch"])
        self.assertEqual(active["contrast"], ["tiled"])
        h.append(self.sample(mechanism=standard, round=2))
        self.assertEqual(sched.m2_groups(groups,h,stage=2)[self.rid]["mechanisms"], menu)

    def test_m2_coder_sees_real_tile_waste_and_resource_pressure(self):
        row = {"dims":[16,16,16], "grid":[1,1,1], "static":{"vgpr_count":34,"vgpr_spill_count":0}}
        group = dict(details=[row])
        self.assertEqual(roles.m2_geometry(group)[0]["spills"],0)
        hints = roles.m2_tiles(group,{"bm":[32,64],"bn":[32]})
        self.assertEqual([r[:4] for r in hints["rows"]],[[32,32,1,25.0],[64,32,1,12.5]])

    def test_uneven_gemm_grid_can_retile_the_measured_layout_without_a_forced_fallback(self):
        mech = "catalog/pipeline=kmajor_double_buffer"
        other = "catalog/pipeline=reg_prefetch"
        rows = [dict(shape="private1", dims=[384,512,384], grid=[4,3,1], vs_torch=1.1, us=30),
                dict(shape="private2", dims=[2048,1024,512], grid=[8,16,1], vs_torch=1.7, us=250)]
        group = dict(weakest=1.1, mechanisms=[mech,other], details=rows, implementation="packed")
        h = [self.sample(mechanism=mech,promote=True,statuses={"a":"gain"},
                         knobs=dict(bm=128,bn=128,bk=32,wm=2,wn=2))]
        active = sched.m2_groups({self.rid: group},h,stage=2)[self.rid]
        self.assertIn("uneven_grid",active["events"])
        self.assertEqual(active["mechanisms"],[mech,other])
        table = roles.m2_tiles(group,dict(bm=[64,128],bn=[64,128]))
        self.assertEqual(len(table["rows"]),4)
        self.assertEqual(table["rows"][0],[64,64,48,100.,60.,32.])
        self.assertEqual(table["rows"][-1],[128,128,12,100.,15.,64.])
        self.assertNotIn("private",str(table))
        rows[0]["grid"]=[8,12,1]
        self.assertEqual(sched.m2_groups({self.rid:group},h,stage=2)[self.rid]["mechanisms"],[other])

    def test_gemm_plan_and_coder_keep_the_installed_tile_after_failed_attempts(self):
        current = build_safe_portfolio("matmul_v1")
        rid = "large_square"
        mech = "catalog/pipeline=kmajor_prefetch"
        rows = [dict(shape="private",dims=[384,384,384],grid=[3,3,1],vs_torch=1.2,us=33)]
        group = dict(weakest=1.2, mechanisms=[mech],details=rows,implementation="packed")
        h = [self.sample(rid,mechanism=mech,promote=True,statuses={"private":"gain"},
                         knobs=dict(bm=128,bn=128,bk=16,wm=2,wn=2,kk_dbuf=True,
                                    static_lds_bytes=8192,tm=4,tn=4,menu_pipeline="kmajor_prefetch"))]
        h.extend(self.sample(rid,round=i,mechanism=mech,knobs=dict(bm=32,bn=32,bk=32))
                 for i in range(2,6))
        offered = sched.m2_groups({rid:group},h,stage=2)
        row = roles.m2_plan_payload(current,offered,h,2,10)["groups"][0]
        self.assertEqual(row["installed"]["round"],1)
        self.assertEqual(row["installed"]["knobs"]["bn"],128)
        data = dict(binding=dict(regime=rid,mechanism=mech,context={"task_key":"matmul_v1"}),
                    intent=dict(hypothesis="retile",batch="hidden",pending_gain={"round":2}),
                    knobs={"bm":[32,64,128],"bn":[32,64,128]},parent={"source":"hidden"},contract={})
        req = roles.m2_coder_payload(data,h,group)
        self.assertEqual(req["evidence"]["installed"],row["installed"])
        self.assertEqual(req["intent"],dict(hypothesis="retile",pending_gain={"round":2}))
        self.assertEqual(row["installed"]["knobs"],dict(bm=128,bn=128,bk=16,wm=2,wn=2,kk_dbuf=True))
        self.assertIn("tm",h[0]["knobs"])
        self.assertNotIn("private",str(row))
        self.assertNotIn("hidden",str(req))

    def test_packed_operand_selection_is_bound_to_the_judges_pipeline(self):
        from agent.hip_forge_actions import materialize_action, proposal_request
        parent = build_safe_portfolio("matmul_v1")
        rid = "large_square"
        for pipe in ("kmajor_f16_prefetch", "kmajor_f16_double_buffer"):
            mech = "catalog/pipeline=" + pipe
            self.assertNotIn(mech,actions(parent,"K")[rid])
            self.assertIn(mech,actions(parent,"M2")[rid])
            self.assertNotIn(mech,actions(build_safe_portfolio("matmul_bias_silu_v1"),"M2")[rid])
            spec, _ = proposal_request(parent.task_key,mech,"test",[])
            self.assertEqual(spec["properties"]["pipeline"]["enum"],[pipe])
            self.assertNotIn("precision",spec["properties"])
            lock = dict(regime=rid,mechanism=mech,source=variant_for(parent,rid).source_sha256,
                        round=1,parent_bundle="C0")
            proposal = dict(ticket="test", action="instantiate_skeleton",steps="pack four",risk="tail",
                            pipeline=pipe,bm=64,bn=64,bk=16,wm=2,wn=2,group_m=1,kk_dbuf=0)
            variant, knobs = materialize_action(parent,lock,proposal,tag="test",arm="M2",attempt=0)
            self.assertEqual(knobs["precision"],"f16_mmac")
            self.assertIn("hlk_mmac_f32_16x16x16_f16",variant.hip_source)

    def test_consumed_split_does_not_discard_other_valid_steps(self):
        from agent.hip_forge_search import m2_decision
        choice = "tall_narrow::" + self.cat
        remaining = {"choice":choice,"stage":2,"rank":2,"hypothesis":"retry","falsifier":"loss"}
        state = {"pending":[remaining],"stage":2,"plans":2,"batch":"x","events":{"split-last-round"}}
        offer = dict(groups=self.groups,blocked={},stall_cooldowns={},remaining=11)
        with patch("agent.hip_forge_search.invoke", side_effect=AssertionError("unnecessary Judge")):
            got = m2_decision(None,None,{"arm":"M2","model":"test"},self.parent,offer,
                              [self.sample(action="split")],None,state)
        self.assertEqual(got["choice"], choice)

    def test_misaligned_b_core_slot_is_a_measured_refinement_not_a_stage_one_template(self):
        from agent.hip_forge_actions import materialize_action
        from optimization.hip_gfx936_library import extract_slots
        name = "GEMM_MASKED_B_ORDER"
        slot = "slot_patch/" + name
        for task in ("matmul_v1", "matmul_bias_silu_v1"):
            parent = build_safe_portfolio(task)
            pipe = "kmajor_prefetch"
            mech = "catalog/pipeline=" + pipe
            proposal = dict(ticket="test", action="instantiate_skeleton", steps="pack", risk="tail",
                            pipeline=pipe, bm=64, bn=64, bk=32, wm=2, wn=2, group_m=1, kk_dbuf=0)
            for rid, arm in (("large_square", "M2"), ("irregular_tail", "F"), ("irregular_tail", "M2")):
                lock = dict(regime=rid, mechanism=mech, source=variant_for(parent, rid).source_sha256,
                            round=1, parent_bundle="C0")
                variant, _ = materialize_action(parent, lock, proposal, tag="test", arm=arm, attempt=0)
                exposed = arm == "M2" and rid == "irregular_tail"
                self.assertEqual(name in extract_slots(variant.hip_source), exposed)
            current = parent.with_variant(variant)
            self.assertIn(slot, actions(current, "M2")[rid])
            groups = {rid: dict(weakest=.91, mechanisms=[mech, slot], details=[], implementation=variant.primitive_id)}
            self.assertNotIn("slot_patch/GEMM_MASKED_A_ROTATION", actions(current, "M2")[rid])
            h = [self.sample(rid, mechanism=mech, promote=True)]
            self.assertNotIn(slot, sched.m2_groups(groups, h, stage=1)[rid]["mechanisms"])
            offer = sched.m2_groups(groups, h, stage=2)[rid]
            self.assertIn("masked_b_stride", offer["events"])
            self.assertIn(slot, offer["mechanisms"])
            patch_lock = dict(lock, mechanism=slot, round=2, parent_bundle="P", source=variant.source_sha256)
            edit = dict(ticket="test", action="slot_patch", steps="remap", risk="coverage", slot_id=name,
                        replacement_code="return make_uint2(linear % columns, linear / columns);")
            edited, _ = materialize_action(current, patch_lock, edit, tag="test", arm="M2", attempt=0)
            self.assertEqual(edited.launch_spec, variant.launch_spec)
            self.assertNotEqual(edited.source_sha256, variant.source_sha256)
            self.assertEqual(extract_slots(edited.hip_source)[name]["body"].strip(), edit["replacement_code"])
            retile = dict(lock, round=3, parent_bundle="Q", source=edited.source_sha256)
            after, facts = materialize_action(current.with_variant(edited),retile,dict(proposal,bm=32),
                                              tag="test",arm="M2",attempt=0)
            self.assertEqual(facts["inherited_slot"],name)
            self.assertEqual(extract_slots(after.hip_source)[name]["body"].strip(),edit["replacement_code"])
            self.assertNotEqual(after.launch_spec,edited.launch_spec)
            self.assertTrue(after.primitive_id.endswith("+slot:"+name))
            fresh, facts = materialize_action(current,dict(lock,source=variant.source_sha256),
                                              dict(proposal,bm=32),tag="test",arm="M2",attempt=0)
            self.assertNotIn("inherited_slot",facts)
            self.assertNotEqual(extract_slots(fresh.hip_source)[name]["body"].strip(),edit["replacement_code"])
            h.append(self.sample(rid, round=2, mechanism=slot, action="slot_patch", promote=True))
            self.assertNotIn(slot, sched.m2_groups(groups, h, stage=2)[rid]["mechanisms"])
            groups[rid]["implementation"] = edited.primitive_id
            groups[rid]["weakest"] = 1.7
            self.assertEqual({}, sched.m2_groups(groups, h, stage=2))

    def test_masked_matrix_rewrite_exposes_only_the_b_permutation(self):
        from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip, extract_slots
        for pipe in ("reg_prefetch", "reg_double_buffer"):
            kernel = make_mmac_gemm_kmaj_hip(pipeline=pipe, masked_slots=True)
            self.assertEqual(set(extract_slots(kernel.hip_source)), {"GEMM_MASKED_B_ORDER"})
            self.assertIn("load_tile_masked(0, kt * BK);", kernel.hip_source)
            self.assertIn("compute_tile(0);", kernel.hip_source)
