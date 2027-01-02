"""Tests for hardware choices independent of task names or measurements from another run."""
import inspect
import re

import pytest

from agent import hip_forge_local as local
from agent import hip_forge_roles as roles
from agent import hip_forge_routes as routes
from agent import hip_forge_schedule as schedule
from agent import hip_forge_search as search


def group():
    work = dict(grid_blocks=100, terms_per_result=512, cancellation_possible=True)
    return dict(weakest=.8, mechanisms=["catalog/a", "slot_patch/edit"], details=[dict(grid=[100,1,1])],
                bottleneck_profile=dict(ranked_tags=["cu_underfilled","memory_or_coalescing_bound"],
                                        shapes=[dict(metrics={"analytical_roofline":work,"measured":{"us":7}})]))


def options():
    data = {"64/1/8":[64,[200]], "128/1/8":[128,[200]], "64/2/8":[128,[100]],
            "64/4/8":[256,[50]], "64/1/1":[64,[200]], "64/2/2":[128,[100]]}
    return dict(launch_order=["threads_per_row","rows_per_block","vec_width"],launch_tuple=list(data),
                analytical_roofline={"by_tuple":data},
                source_syntax={k:dict(wide_types=[] if k.endswith("/2") else ["uint4"]) for k in data})


def test_reachable_grid_packing_and_dead_width_are_joint_choices():
    g = group()
    o = options()
    assert routes.select_keys(g,o,{},"more_blocks") == ["64/1/8"]
    assert routes.select_keys(g,o,{},"pack_short_work") == ["64/2/8"]
    assert routes.select_keys(g,o,{},"coalesce") == ["64/1/8","64/2/8"]
    assert routes.select_keys(g,o,{},"localize") == ["64/1/8","64/2/8"]
    assert not routes.more([101,79],[100,80])
    assert routes.more([101,80],[100,80])
    assert len(o["launch_tuple"]) == 6


def test_joint_route_binds_strategy_without_redirecting_choice():
    g = group()
    g["routes"] = routes.menu(g,{"catalog/a":(options(),{})})
    assert "cu_underfilled/more_blocks|slot_patch/edit" not in g["routes"]
    assert "memory_or_coalescing_bound/coalesce|slot_patch/edit" in g["routes"]
    chosen = "cu_underfilled/more_blocks|catalog/a"
    raw = dict(rank_0=1, route_0=chosen, idea_0="more independent output blocks")
    step, = roles.m2_steps({"g":g},raw,stage=1,hardware=True)
    assert (step["choice"],step["strategy"]) == ("g::catalog/a","more_blocks")
    with pytest.raises(ValueError):
        roles.m2_steps({"g":g},dict(raw,route_0=chosen.replace("catalog/a","slot_patch/edit")),
                       stage=1,hardware=True)


def test_direction_filter_does_not_reopen_depleted_menu():
    g = group()
    g["details"][0]["grid"] = [200,1,1]
    assert not routes.select_keys(g,options(),{},"more_blocks")
    assert not any("more_blocks" in s for s in routes.menu(g,{"catalog/a":(options(),{})}))
    assert "task_key" not in inspect.getsource(routes)
    assert not re.search(r"\b[MSLD]\d\d\b",inspect.getsource(routes))


def test_split_beats_old_paid_steps_and_is_only_revalidated_on_its_own_group():
    g = dict(group(),split_options={"e":{}},mechanisms=["catalog/a","split/e"])
    selected = schedule.hw_groups({"a":g,"b":group()},[],stage=2)
    assert selected["a"]["mechanisms"] == ["split/e"]
    assert "catalog/a" in selected["b"]["mechanisms"]
    plan = [dict(choice="b::catalog/a"),dict(choice="a::split/e")]
    assert search.hw_next(plan,[])["choice"]=="a::split/e"
    assert plan == [dict(choice="b::catalog/a")]


def test_numeric_miss_and_repeated_control_change_the_next_trial():
    g = dict(group(),mechanisms=["catalog/a","catalog/b"])
    trial = dict(target="a",action="instantiate_skeleton",mechanism="catalog/a",promote=False,round=1,
                 numeric_failure={"stage":"gate2_published"})
    active = schedule.hw_groups({"a":g},[trial],stage=2)
    assert active["a"]["mechanisms"]==["catalog/b"]
    assert g["mechanisms"]==["catalog/a","catalog/b"]
    block = dict(target="b",promote=False,blocked_by=["a"],round=2)
    trial = dict(trial,numeric_failure=None,strategy="coalesce")
    active = schedule.hw_groups({"a":g},[trial,block],stage=2)
    assert active["a"]["avoid_strategy"]=="coalesce"
    assert not any("coalesce" in v for v in routes.menu(active["a"],{}))


def test_slot_noop_is_lexical_and_projection_guidance_is_generic():
    assert local.same_code("x += y;", " /* edit */ x+= y; // noop")
    assert not local.same_code("x ++ + y;", "x + ++y;")
    assert not local.same_code("x=1;", "x=2;")
    assert not local.same_code('f("A");','f("B");')
    assert "bijection" in local.edit_contract("return make_uint2(n / stride, n % stride);")
    assert "bijection" not in local.edit_contract("a += p[j];")


@pytest.mark.parametrize("task",["reduce_sum_v1","matmul_v1","residual_rmsnorm_v1","swiglu_fp16_v1"])
def test_joint_plan_to_live_factory(task):
    from optimization.hip_geometry_routing import group_shapes, variant_for
    from optimization.hip_safe_baseline import build_safe_portfolio
    from agent.hip_forge_bottleneck import attach_profiles
    from unittest.mock import patch
    from pathlib import Path
    portfolio = build_safe_portfolio(task)
    groups, work = {}, {}
    for rid, rows in group_shapes(portfolio).items():
        details = []
        for row in rows:
            dims = row["values"]
            details.append(dict(shape=row["shape_id"],dims=dims,grid=[80,1,1],threads=64,
                                us=13.,vs_torch=.8,wall_iqr=.02,graph="g"))
            work[row["shape_id"]] = dict(output_shape=dims[:2], terms_per_result=dims[-1],
                                         cancellation_possible=True,aligned_vec_eligible=False)
        groups[rid] = dict(weakest=.8,details=details,visits=0,
                           mechanisms=search.hw_menu(portfolio,search.actions(portfolio,"M2"),[],stage=1)[rid])
    offer = dict(groups=groups,planner="hw_bottleneck",remaining=10,parent_bundle="current",stall_cooldowns={})
    attach_profiles(offer,work,{})
    def decide(*args, **kw):
        assert len(str(kw["payload"]).encode())<60000
        assert len(kw["payload"]["groups"])==len(groups)
        return {k:v["enum"][0] if "enum" in v else "try" for k,v in kw["spec"]["properties"].items()}
    state = dict(stage=1,pending=[],plans=0)
    with patch.object(search,"invoke",side_effect=decide), patch.object(search,"save"):
        d = search.m2_decision(None,None,dict(planner="hw_bottleneck",model="test"),portfolio,
                               offer,[],Path("."),state)
    rid,m = roles.target_of(d["choice"])
    locked = dict(regime=rid,mechanism=m,source=variant_for(portfolio,rid).source_sha256,
                  round=1,parent_bundle="current")
    spec,opt = search.hw_route_request(portfolio,locked,groups[rid],d,[],[],"ticket",0,True)
    assert opt["launch_tuple"]
    reply = {k:v["enum"][0] if "enum" in v else "test" for k,v in spec["properties"].items()}
    actual = search.decode_proposal(reply,opt)
    roles.validate(actual,search.proposal_schema(task,m,"ticket"))
    payload = roles.hw_coder_payload(portfolio,locked,groups[rid],d,[],spec,options=opt)
    assert set(payload["analytical_roofline"]["by_tuple"]) == set(opt["launch_tuple"])
    if "accum_mode" in actual:
        assert actual["accum_mode"] != "fp32"
    if "bm" in actual:
        assert actual["bm"] % (16*actual["wm"]) == 0
        assert len(str(payload).encode()) < 24000
        assert "layout_order" not in payload["analytical_roofline"]
        if "pad_b" in actual:
            # Independent layout choices include invalid combinations. Gate 0 must still reject them.
            if actual["b_layout"] == "transposed_vec4" and actual["pad_b"] % 4:
                with pytest.raises(ValueError, match="pad_b"):
                    search.materialize_action(portfolio,locked,actual,tag="ticket",arm="M2",attempt=0)
            actual["pad_b"] = next(p for p in spec["properties"]["pad_b"]["enum"] if p%4==0)
            actual["pad_a"] = next(p for p in spec["properties"]["pad_a"]["enum"] if (p+actual["bk"])%4==0)
        search.materialize_action(portfolio,locked,actual,tag="ticket",arm="M2",attempt=0)


@pytest.mark.parametrize("changed",[False, True])
def test_noop_ends_turn_but_real_error_gets_one_repair(tmp_path,monkeypatch,changed):
    from unittest.mock import Mock
    from types import SimpleNamespace
    parent = SimpleNamespace(hip_source="unchanged",launch_spec=SimpleNamespace(to_dict=lambda:{}))
    monkeypatch.setattr(search,"variant_for",lambda *_:parent)
    monkeypatch.setattr(search,"verify_binding",lambda lock,**k:roles.digest(lock))
    monkeypatch.setattr(search,"group_shapes",lambda p:{"g":[]})
    monkeypatch.setattr(search,"proposal_identity",lambda *_:{"fingerprint":"same"})
    monkeypatch.setattr(search,"read",lambda *_:locked)
    monkeypatch.setattr(search,"hw_coder_payload",lambda *a,**k:dict(only_editable_body="x+=y;",
                        edit_contract="preserve output",tried_knobs_by_target={"g":[]}))
    def answer(*args,**kw):
        if kw["role"]=="debugger":
            assert "bad type" in args_payload[-1]["diagnostic"]
        elif changed:
            return dict(ticket=kw["payload"]["ticket"], action="slot_patch",slot_id="edit",replacement_code="x+=z;")
        return dict(ticket=kw["payload"]["ticket"], action="slot_patch",slot_id="edit",replacement_code="x += y;")
    args_payload = []
    monkeypatch.setattr(search,"save",lambda p,data:args_payload.append(data))
    monkeypatch.setattr(search,"invoke",Mock(side_effect=answer))
    monkeypatch.setattr(search,"materialize_action",Mock(side_effect=ValueError("bad type")))
    monkeypatch.setattr(search,"run_challenge",Mock(side_effect=AssertionError))
    locked = dict(regime="g",mechanism="slot_patch/edit",source="live")
    record = {}
    search.implement(engine=None,transport=None,context=dict(arm="M2",planner="hw_bottleneck",model="test"),
        current=SimpleNamespace(task_key="anonymous"),receipt={},anchor={},offer={"groups":{"g":{"bottleneck_profile":{}}}},
        history=[],budget=None,folder=tmp_path,locked=locked,record=record,
        decision=dict(bottleneck="unknown",strategy="inspect",stage=2,hypothesis="test",batch="held"))
    assert record["reasons"][0]=="unchanged_route"
    assert [x["role"] for x in record["attempts"]]==(["coder","debugger"] if changed else ["coder"])
    assert search.materialize_action.call_count == int(changed)
    assert args_payload[-1]["stage"] == "gate0_unchanged_slot"
    search.run_challenge.assert_not_called()


def failed_split():
    return dict(target="g", action="split", stage=2, round=3, promote=False,
                mechanism="split/e", source_group="active", group_launch="launch",
                reasons=["inherited_anchor_not_preserved"], local_gains=[],
                statuses={"p":"gain", "q":"gain"}, split_evidence={"round":1,"graph":"tested"})


def test_recover_measured_split_once_on_same_source_only():
    prior = dict(round=1, target="g", action="instantiate_skeleton", mechanism="catalog/a",
                 source_group="active", group_launch="launch", graph_key="tested", promote=False,
                 local_gains=["p","q"], knobs={"width":4})
    g = dict(group(), weakest=2.1, visits=2)
    history = [prior, dict(round=2,target="other",promote=False), failed_split()]
    active = schedule.hw_groups({"g":g},history,stage=2)
    assert active["g"]["mechanisms"] == ["catalog/a"]
    assert "retry_whole_group" in active["g"]["events"]
    assert active["g"]["pending"]["knobs"] == prior["knobs"]
    history.append(dict(round=4,target="g",stage=2,promote=False,action="instantiate_skeleton"))
    assert not schedule.hw_groups({"g":g},history,stage=2)
    for change in [dict(source_group="changed"),dict(group_launch="changed"),dict(promote=True),
                   dict(statuses={"p":"gain","q":"unstable"}),dict(reasons=["split_validation_failed"])]:
        assert not schedule.hw_groups({"g":g},history[:2]+[dict(failed_split(),**change)],stage=2)
    assert not schedule.hw_groups({"g":dict(g,mechanisms=["slot_patch/edit"])}, history[:3],stage=2)


def test_recovery_uses_existing_paid_work_without_changing_hypotheses():
    plan = [dict(choice="other::catalog/a"),dict(choice="g::catalog/b", events=["retry_whole_group"])]
    assert search.hw_next(plan,[])["choice"]=="g::catalog/b"
    assert plan==[dict(choice="other::catalog/a")]


def test_bound_edit_anchor_and_local_context():
    body = "    total += values[i];\n"
    prefix = "float total = 0;\n" + "    unrelated();\n"*450
    source = prefix + "for (int i=0; i<n; ++i) {\n" + body + "}\nwrite(total);\n"
    ctx = local.edit_context(source, body)
    assert "float total" in ctx and "i<n" in ctx and "write(total)" in ctx
    assert len(ctx) < 2000 and body.strip() not in ctx
    g = group()
    g["routes"] = ["memory_or_coalescing_bound/coalesce|slot_patch/edit"]
    roles.bind_edits(g, {"slot_patch/edit":body})
    assert len(g["routes"])==1
    raw = dict(route_0=g["routes"][0],rank_0=1,idea_0="reorder independent reads at values[i]")
    step, = roles.m2_steps({"g":g},raw,stage=2,hardware=True)
    assert step["choice"]=="g::slot_patch/edit"
    assert step["edit_anchor"]==body.strip()
    assert not local.edit_anchors("  // a = b;\n#pragma unroll\n{}")
    assert local.edit_anchors("return make_uint2(k / n, k % n);")


@pytest.mark.parametrize("pipeline",["sync","reg_prefetch","double_buffer","kmajor_double_buffer"])
def test_layout_depth_is_an_explicit_model_choice(pipeline):
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for
    port = build_safe_portfolio("matmul_v1")
    rid = next(iter(group_shapes(port)))
    lock = dict(regime=rid,mechanism="catalog/pipeline="+pipeline,round=1,parent_bundle="live",
                source=variant_for(port,rid).source_sha256)
    g = group()
    g["bottleneck_profile"]["shapes"][0]["metrics"]["analytical_roofline"]["output_shape"]=[65,129]
    spec,opt = search.hw_route_request(port,lock,g,dict(events=[],strategy="reuse"),[],[],"a",0,True)
    values = spec["properties"]["launch_tuple"]["enum"]
    assert opt["constraints"]["source"] == "factory_validation"
    assert len(values)>20
    # The factory still validates the submission. The model owns the independent fields.
    assert spec["properties"]["bk"]["enum"] == list(search.proposal_schema(
        port.task_key,lock["mechanism"],"a")["properties"]["bk"]["enum"])
    assert len(spec["properties"]["bk"]["enum"]) > 1
    assert "layout_pairs" not in opt and "layout_order" not in opt["analytical_roofline"]
    assert all(len(t.split("/"))==4 for t in values)
    for bk in spec["properties"]["bk"]["enum"]:
        answer = {k:v["enum"][0] if "enum" in v else "test" for k,v in spec["properties"].items()}
        actual = search.decode_proposal(dict(answer,bk=bk),opt)
        assert actual["bk"] == bk
    assert min(opt["analytical_roofline"]["min_useful_output_pct"].values()) < 100


@pytest.mark.parametrize("pipe",["reg_prefetch","double_buffer","kmajor_prefetch"])
def test_wire_grammar_exactly_preserves_legal_multifield_choices(pipe):
    from itertools import product
    from agent.hip_forge_model import check_schema
    from agent.hip_forge_routes import check_tile, conditional_tiles
    from agent.hip_forge_actions import proposal_schema,decode_proposal
    props=proposal_schema("matmul_v1","catalog/pipeline="+pipe,"challenge")["properties"]
    options=dict(launch_order=["bm","bn","wm","wn"],
                 launch_tuple=["128/128/2/2","64/64/4/4","128/128/1/1"])
    for field in options["launch_order"]:
        del props[field]
    props["launch_tuple"]=roles.enum(options["launch_tuple"])
    wire=conditional_tiles(roles.schema(props))
    fields=[k for k in props if k in ("pipeline","bk","b_layout","pad_a","pad_b","precision","launch_tuple")]
    def combos(p):
        return set(product(*(p[k]["enum"] for k in fields)))
    valid=set()
    all_options=combos(props)
    for values in all_options:
        try:
            check_tile(decode_proposal(dict(zip(fields,values)),options))
            valid.add(values)
        except ValueError:
            pass
    assert valid and all_options-valid
    allowed=set()
    for block in wire["anyOf"]:
        p=block["properties"]
        assert set(p)==set(props) and p["action"]==props["action"]
        allowed.update(combos(p))
        example={k:v["enum"][0] if "enum" in v else "ok" for k,v in p.items()}
        roles.validate(example,wire)
        check_schema(example,wire)
    assert allowed==valid
    bad=dict(example,**dict(zip(fields,next(iter(all_options-valid)))))
    for fn in [roles.validate,check_schema]:
        with pytest.raises(ValueError):
            fn(bad,wire)


def test_packing_costs_are_geometry_not_measured_occupancy():
    table = routes.packing_costs(options(), {"rows_per_block":[1,2,4]})
    assert table["by_rows_per_block"]["1"] == [200,100.,16.7]
    assert table["by_rows_per_block"]["4"] == [50,62.5,37.5]
    assert "occupancy" not in str(table)


def test_conditional_fields_keep_depth_and_remove_only_factory_conflicts():
    from agent.hip_forge_routes import tile_domain
    base = dict(pipeline=["reg_prefetch"],precision=["f32_mmac","f32_mmac_lds_f16"],
                pad_a=[2,4,8],pad_b=[2,4,8],bk=[16,32,64],
                b_layout=["transposed_vec4","row_major","transposed_vec2"])
    keys = ["128/128/1/1","64/64/4/4","32/32/1/1"]
    opt = tile_domain(keys, base)
    assert opt["launch_tuple"] == keys
    assert tile_domain(keys, dict(base,precision=["f32_mmac"]))["launch_tuple"] == keys[1:]
    assert opt["fields"]["bk"] == base["bk"]
    assert set(opt["layout"]["f32_mmac"])=={"row_major","transposed_vec2"}
    assert set(opt["layout"]["f32_mmac_lds_f16"])=={"row_major","transposed_vec4"}
    assert opt["layout"]["f32_mmac_lds_f16"]["transposed_vec4"]["pad_b"]==[4,8]
    assert set(tile_domain(keys[::-1], base)["launch_tuple"])==set(opt["launch_tuple"])
    assert not tile_domain(keys,dict(base,precision=["f32_mmac"],b_layout=["transposed_vec4"]))["launch_tuple"]
    conflict=dict(bm=64,bn=64,wm=4,wn=4,pipeline="reg_prefetch",bk=32,pad_a=4,pad_b=4,
                  precision="f32_mmac",b_layout="transposed_vec4")
    repair=tile_domain(keys,base,conflict)
    assert repair["one_field_repairs"]["precision"]==["f32_mmac_lds_f16"]
    assert "bk" not in repair["one_field_repairs"]
    assert set(repair["one_field_repairs"]["b_layout"])=={"row_major","transposed_vec2"}


def test_k_major_prefetch_is_checked_before_materialization():
    from agent.hip_forge_routes import tile_domain
    d=dict(pipeline=["kmajor_prefetch"],bk=[16,32,64],kk_dbuf=[0,1])
    keys=["128/128/1/1","128/128/2/2","128/128/4/4"]
    table=tile_domain(keys,d)
    assert table["launch_tuple"]==keys
    assert table["depths"][keys[0]]==[16]
    assert table["depths"][keys[1]]==[16,32,64]


def test_prune_unaffordable_source_before_judge_and_keep_cheap_actions():
    from agent.hip_forge_schedule import Ledger, Limits
    ledger = Ledger(Limits(10,49,352000,1320,120,150,700,1900),clock=lambda:807,start_time=0,
                    thinking="selective")
    menu = {"a":["custom_hip_patch","slot_patch/x"],"b":["catalog/v=1","split/p"]}
    filtered,cost = search.price_actions(menu,ledger)
    assert filtered == {"a":[],"b":["catalog/v=1","split/p"]}
    assert cost["long_calls"]==0 and cost["seconds_available"]==393
    ledger.clock=lambda:0
    assert search.price_actions(menu,ledger)[0]==menu
    assert search.price_actions(menu,ledger)[1]["long_calls"]>=1
    ledger.clock=lambda:807
    ledger.thinking="off"
    assert search.price_actions(menu,ledger)[0]==menu


def test_same_parent_ineffective_edit_invalidates_paid_step_not_others():
    from types import SimpleNamespace
    hist=[dict(target="a",source_group="src",mechanism="slot_patch/x",strategy="coalesce",
               reasons=["duplicate_device_code"],round=1)]
    plans=[dict(choice=k+"::slot_patch/x",strategy="coalesce") for k in ("b","c")]
    from unittest.mock import patch
    with patch.object(search,"variant_for",side_effect=lambda p,k:SimpleNamespace(source_sha256=p[k])):
        state=dict(stage=1,plans=1,pending=plans[:])
        search.refresh_paid(state,{"b":["slot_patch/x"],"c":["slot_patch/x"]},hist,{"b":"src","c":"other"})
        assert state["pending"]==plans[1:] and state["stage"]==1
        search.refresh_paid(state,{"b":["custom_hip_patch"],"c":[]},hist,{"b":"src","c":"other"})
        assert not state["pending"] and state["stage"]==2


def test_failed_arithmetic_is_removed_even_when_pipeline_is_reused():
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for
    port = build_safe_portfolio("matmul_v1")
    rid = next(iter(group_shapes(port)))
    m = "catalog/pipeline=sync"
    g = dict(group(),mechanisms=[m])
    g["bottleneck_profile"]["shapes"][0]["metrics"]["analytical_roofline"]["output_shape"]=[65,129]
    hist=[dict(target=rid,round=1,mechanism=m,action="instantiate_skeleton",
               numeric_failure={"knobs":{"precision":"f16_mmac"}})]
    live = schedule.hw_groups({rid:g},hist,stage=2)[rid]
    assert "change_arithmetic" in live["events"]
    lock=dict(regime=rid,mechanism=m,round=2,parent_bundle="trial",source=variant_for(port,rid).source_sha256)
    spec,_=search.hw_route_request(port,lock,live,dict(events=live["events"],strategy="reuse"),[],[],"x",0,True)
    assert spec["properties"]["precision"]["enum"]==["f32_mmac"]
