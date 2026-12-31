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
        self.assertEqual(hints["rows"],[[32,32,1,25.0],[64,32,1,12.5]])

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
            rotate = "slot_patch/GEMM_MASKED_A_ROTATION"
            self.assertIn(rotate, actions(current, "M2")[rid])
            groups[rid]["mechanisms"].append(rotate)
            h = [self.sample(rid, mechanism=mech, promote=True)]
            self.assertNotIn(slot, sched.m2_groups(groups, h, stage=1)[rid]["mechanisms"])
            offer = sched.m2_groups(groups, h, stage=2)[rid]
            self.assertIn("masked_b_stride", offer["events"])
            self.assertIn(slot, offer["mechanisms"])
            self.assertNotIn(rotate, offer["mechanisms"])
            patch_lock = dict(lock, mechanism=slot, round=2, parent_bundle="P", source=variant.source_sha256)
            edit = dict(ticket="test", action="slot_patch", steps="remap", risk="coverage", slot_id=name,
                        replacement_code="return make_uint2(linear % columns, linear / columns);")
            edited, _ = materialize_action(current, patch_lock, edit, tag="test", arm="M2", attempt=0)
            self.assertEqual(edited.launch_spec, variant.launch_spec)
            self.assertNotEqual(edited.source_sha256, variant.source_sha256)
            self.assertEqual(extract_slots(edited.hip_source)[name]["body"].strip(), edit["replacement_code"])
            h.append(self.sample(rid, round=2, mechanism=slot, action="slot_patch", promote=True))
            self.assertNotIn(slot, sched.m2_groups(groups, h, stage=2)[rid]["mechanisms"])
            groups[rid]["implementation"] = edited.primitive_id
            self.assertIn(rotate, sched.m2_groups(groups, h, stage=2)[rid]["mechanisms"])
            groups[rid]["weakest"] = 1.7
            self.assertEqual({}, sched.m2_groups(groups, h, stage=2))

    def test_rotation_changes_the_same_physical_address_on_a_writes_and_fragment_reads(self):
        from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip
        for precision in ("f16_mmac", "f32_mmac"):
            for overlap in (False, True):
                k = make_mmac_gemm_kmaj_hip(precision=precision, kk_dbuf=overlap, fused_epilogue="plain",
                                            masked_slots=True)
                words = [line for line in k.hip_source.splitlines() if "sA[buf]" in line]
                self.assertGreaterEqual(len(words), 6)
                for line in words:
                    self.assertEqual(line.count("sA[buf]"), line.count("a_column("))
                self.assertIn("GEMM_MASKED_A_ROTATION", k.hip_source)

    def test_rotation_coder_receives_offset_scope_separate_from_the_callers_address(self):
        data = dict(binding={"regime":"irregular_tail","mechanism":sched.MASKED_A_SLOT,
                             "context":{"task_key":"matmul_v1"}}, parent={"source":"caller"},
                    contract={}, only_editable_body="return 0u;")
        group = dict(details=[], weakest=1.1, implementation="packed")
        result = roles.m2_coder_payload(data, [], group)
        self.assertEqual(result["contract"]["arguments"], ["k_pair", "rows", "pairs"])
        self.assertIn("offset", result["contract"]["mapping"])
        self.assertNotIn("row +", result["contract"]["mapping"])
        self.assertNotIn("source", result["parent"])

    def test_masked_pipeline_requires_two_stages_and_a_measured_b_edit(self):
        from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip, extract_slots
        slot = "GEMM_MASKED_PIPELINE"
        for pipe in ("reg_prefetch", "reg_double_buffer"):
            k = make_mmac_gemm_kmaj_hip(pipeline=pipe, masked_slots=True)
            self.assertEqual(slot in extract_slots(k.hip_source), pipe=="reg_double_buffer")
        self.assertNotIn(slot, extract_slots(make_mmac_gemm_kmaj_hip().hip_source))
        self.assertIn("stage_load(0,", extract_slots(k.hip_source)[slot]["body"])
        rid = "irregular_tail"
        action = "slot_patch/" + slot
        group = dict(details=[], weakest=.9, implementation="packed",
                     mechanisms=[self.cat,action,sched.MASKED_B_SLOT])
        history = [self.sample(rid,promote=True)]
        def options():
            return sched.m2_groups({rid:group},history,stage=2)[rid]["mechanisms"]
        self.assertNotIn(action, options())
        group["implementation"] += "+slot:GEMM_MASKED_B_ORDER"
        history.append(self.sample(rid, round=2,mechanism=sched.MASKED_B_SLOT,action="slot_patch",promote=True))
        self.assertIn(action, options())
        data = dict(binding={"regime":rid, "mechanism":action, "context":{"task_key":"matmul_v1"}},
                    parent={"source":"omitted"},contract={})
        req = roles.m2_coder_payload(data, history, group)
        self.assertIn("stage_load", str(req["contract"]))
        self.assertNotIn("source", req["parent"])
        history.append(self.sample(rid,round=3,mechanism=action,action="slot_patch"))
        self.assertNotIn(action, options())
