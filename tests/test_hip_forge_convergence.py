"""Decision tests for the hardware arm, using no winner tables or device timings."""
import inspect
import json
import re
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from agent import hip_forge_bottleneck as hw
from agent import hip_forge_roles as roles
from agent import hip_forge_schedule as schedule
from agent import hip_forge_search as search


def test_signed_reduction_and_nonnegative_statistics_are_different_risks():
    x = torch.empty((512, 2048), dtype=torch.float16, device="meta")
    signed = hw.logical_work(lambda a: a.float().sum(-1), (x,))
    stats = hw.logical_work(lambda a: a.float().square().mean(-1), (x,))
    assert signed["cancellation_possible"] is True
    assert stats["cancellation_possible"] is False
    assert hw.logical_work(lambda a: a.float().exp(), (x,))["cancellation_possible"] is None
    assert signed["terms_per_result"] == stats["terms_per_result"] == 2048


def test_packet_cost_separates_shared_and_independent_waves_and_alignment():
    inputs = dict(terms_per_result=512, row_pitch_bytes=[1024], strided_last_axis=False)
    one = hw.packet_cost(inputs, threads_per_row=64, vec_width=8)
    many = hw.packet_cost(inputs, threads_per_row=256, vec_width=8)
    assert one["waves_per_result"] == 1 and one["packet_lane_fill_pct"] == 100
    assert many["waves_per_result"] == 4 and many["packet_lane_fill_pct"] == 25
    assert one["packet_iterations"] == many["packet_iterations"] == 1
    tail = hw.packet_cost(dict(inputs, terms_per_result=513, row_pitch_bytes=[1026]),
                          threads_per_row=64, vec_width=8)
    assert tail["tail_elements"] == 1 and tail["row_pitch_aligned_16B"] is False
    assert hw.packet_cost({}, threads_per_row=128, vec_width=8)["packet_lane_fill_pct"] is None


def test_source_syntax_does_not_promise_vector_execution():
    assert hw.source_traits("// uint4 a; \nfloat x = p[i];")["wide_types"] == []
    assert hw.source_traits("const uint4* p;\n__syncthreads();")["wide_types"] == ["uint4"]
    assert "occupancy" not in json.dumps(hw.source_traits("uint4 x;"))


def test_candidate_map_estimates_tiles_by_output_extents_only():
    out = hw.tile_costs([[65, 64], [64, 128]], {"bm":[32,64], "bn":[64], "wm":[1,2], "wn":[1]})
    assert out["grid_blocks"]["32/64"] == [3,4]
    assert out["grid_blocks"]["64/64"] == [2,2]
    assert out["output_slots_per_lane"]["64/64"] == [64., 32.]
    assert not hw.tile_costs([], {"bm":[64],"bn":[32]})
    assert not hw.tile_costs([[3, 5]], {"vec_width":[1,8]})


def test_convergence_helpers_do_not_dispatch_by_task_or_identity():
    from agent import hip_forge_local as local
    for module in (hw, local, schedule.hw_groups, roles.hw_plan_payload, roles.hw_coder_payload, search.hw_menu):
        code = inspect.getsource(module)
        assert not re.search(r"""['"](?:matmul|softmax|reduce_sum|rmsnorm|residual_rms|swiglu)|\b[MSLD]\d\d\b""", code)
        assert not re.search(r"task_key\s*(?:[!=]=|in\b|\.)", code)


def test_previews_omit_rejected_gate_zero_choices_without_compilation():
    from agent.hip_forge_actions import actions, proposal_schema
    from optimization.hip_geometry_routing import group_shapes, variant_for
    from optimization.hip_safe_baseline import build_safe_portfolio
    port = build_safe_portfolio("swiglu_fp16_v1")
    rid = next(iter(group_shapes(port)))
    mech = actions(port, "M2")[rid][0]
    locked = dict(regime=rid, source=variant_for(port, rid).source_sha256, round=1,
                  parent_bundle="test", mechanism=mech)
    from types import SimpleNamespace
    def gate(abi, variant, *args, **kwargs):
        return SimpleNamespace(passed=variant.launch_spec.block[0] != 128)
    with patch.object(search, "preflight_hip_variant_v7", side_effect=gate), \
         patch.object(search, "evaluate", side_effect=AssertionError):
        _, opt = search.hw_launch_options(port, locked, proposal_schema(port.task_key, mech, "x"),
                                          [], [], tag="x", attempt=0)
    assert opt["launch_tuple"] and all(v[0] != 128 for v in opt["analytical_roofline"]["by_tuple"].values())
    assert opt["source_syntax"] and "measured" not in json.dumps(opt)


LOOP = """
extern "C" __global__ void k(const float* x, float* y) {
    float a = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        a += x[j];
    }
    y[threadIdx.x] = a;
}
"""


def test_local_edit_is_a_reversible_single_body_change_without_marker_injection():
    from agent import hip_forge_local as local
    slot, = local.loop_slots(LOOP)
    assert local.loop_slots(LOOP)[slot]["body"].strip() == "a += x[j];"
    candidate = local.patch_loop(LOOP, slot, "        a = x[j] + a;")
    assert candidate == LOOP.replace("a += x[j];", "a = x[j] + a;")
    assert local.replay_loop(LOOP, candidate, slot) == LOOP
    with pytest.raises(ValueError):
        local.replay_loop(LOOP, candidate.replace("width", "width+1"), slot)
    with pytest.raises(ValueError):
        local.patch_loop(LOOP, slot, "}\ny[0]=0;\n{")


@pytest.mark.parametrize("code", ["__syncthreads();", "return;", "if (j < width) a += x[j];",
                                  "a += hlk_block_sum_f32(v, s);", "a = __shfl_down(a, 2);"])
def test_auto_slot_never_wraps_guards_or_collectives(code):
    from agent import hip_forge_local as local
    assert not local.loop_slots(LOOP.replace("a += x[j];",code))
    assert not local.loop_slots("/*\n" + LOOP + "*/")
    assert not local.loop_slots(LOOP.replace("a += x[j];","// @SLOT:fake\na += x[j];"))


def test_control_dependency_preempts_only_the_owed_visit():
    plan = [dict(choice=g+"::catalog/x") for g in ("slow","control","other")]
    miss = dict(target="slow", promote=False, blocked_by=["control"])
    assert schedule.control_due([miss]) == ["control"]
    assert schedule.control_due([miss,dict(target="control",promote=False)]) == []
    assert not schedule.control_due([miss,dict(target="slow",promote=True)])
    selected = search.hw_next(plan, [miss])
    assert selected == {"choice":"control::catalog/x"}
    assert [d["choice"] for d in plan] == ["slow::catalog/x","other::catalog/x"]


def test_hw_control_does_not_relabel_a_local_gain_as_parameter_failure():
    profile = dict(shapes=[], ranked_tags=[])
    group = dict(mechanisms=["catalog/v=2"], weakest=.7, bottleneck_profile=profile)
    history = [dict(round=i, target="a", mechanism="catalog/v=2", action="instantiate_skeleton",
                    local_gains=["one"], statuses={"one":"gain"}, blocked_by=["b"], promote=False)
               for i in (1,2)]
    plan = schedule.hw_groups({"a":group,"b":group}, history, stage=2)
    assert "two_parameter_misses" not in plan["a"]["events"]
    assert "blocking_other_gains" in plan["b"]["events"]


def test_healthy_repeated_headroom_alone_is_not_a_fresh_event():
    profile = dict(shapes=[dict(metrics=dict(measured={"us":10}, analytical_roofline={"wall_gap_us":8}))],
                   ranked_tags=["cu_underfilled"])
    group = dict(mechanisms=["catalog/v=2"], weakest=2., bottleneck_profile=profile)
    trial = dict(target="a", action="instantiate_skeleton", mechanism="catalog/v=2", round=1,
                 stage=2, statuses={"s":"loss"}, promote=False)
    assert schedule.hw_groups({"a":group}, [], stage=2)
    assert not schedule.hw_groups({"a":group}, [trial], stage=2)
    assert schedule.hw_groups({"a":dict(group,weakest=.95)}, [trial], stage=2)


def test_whole_source_budget_is_global_and_never_double_charged_to_a_control():
    from types import SimpleNamespace
    parent = SimpleNamespace(hip_source=LOOP, primitive_id="generated_c0_body_scaffold")
    menu = {"a":["catalog/v=2", "custom_hip_patch"], "b":["catalog/v=2","custom_hip_patch"]}
    rows = [dict(target="a", stage=i, action="instantiate_skeleton", promote=False) for i in (1,2)]
    with patch.object(search, "variant_for", return_value=parent):
        assert search.hw_menu(None,menu,[],stage=1)["a"] == ["catalog/v=2"]
        once = search.hw_menu(None,menu,rows[:1],stage=2)
        assert any(m.startswith("slot_patch/") for m in once["a"])
        assert "custom_hip_patch" not in once["a"]
        assert "custom_hip_patch" in search.hw_menu(None,menu,rows,stage=2)["a"]
        moved = rows+[dict(target="b",stage=2,action="custom_hip_patch",promote=False)]
        assert "custom_hip_patch" not in search.hw_menu(None,menu,moved,stage=2)["a"]
    assert all("custom_hip_patch" in m for m in menu.values())


def test_hardware_request_uses_source_evidence_and_compact_candidate_loads():
    from agent.hip_forge_actions import proposal_schema
    from optimization.hip_geometry_routing import group_shapes, variant_for
    from optimization.hip_safe_baseline import build_safe_portfolio
    port = build_safe_portfolio("residual_rmsnorm_v1")
    rid, rows = next((k,r) for k,r in group_shapes(port).items() if len(r)==4)
    details = [dict(shape=r["shape_id"], dims=r["values"], grid=[r["values"][0],1,1], threads=128,
                    static={"vgpr_count":24}, us=13.1, vs_torch=.7, wall_iqr=.07, graph="g") for r in rows]
    work = {r["shape_id"]:dict(terms_per_result=r["values"][-1], reduction_results=r["values"][0],
                               row_pitch_bytes=[2*r["values"][-1]], aligned_vec_eligible=True) for r in rows}
    group = dict(details=details, weakest=.7, events=[], pending=None, unblocks=[])
    hw.attach_profiles({"groups": {rid:group}}, work, dict(launch_floor_us=2.))
    mech = "catalog/cache_mode=half_regs"
    locked = dict(regime=rid,source=variant_for(port,rid).source_sha256,mechanism=mech,
                  parent_bundle="current",round=1)
    raw = proposal_schema(port.task_key,mech,"x")
    spec,opt = search.hw_launch_options(port,locked,raw,[],[],tag="x",attempt=0)
    decision = dict(bottleneck="cu_underfilled",strategy="more_blocks",stage=1,
                    events=[],hypothesis="test current mapping")
    data = roles.hw_coder_payload(port,locked,group,decision,[],spec,options=opt)
    cost = data["analytical_roofline"]
    assert cost["packet_by_threads_width"] and "waves_per_result" in cost["packet_columns"]
    assert data["source_syntax"]["wide_types"] and "cross_wave_risk" in json.dumps(data)
    assert data["common_metrics"]["unknown"]["occupancy_pct"] is None
    assert list(data["actions"]) == ["cu_underfilled"]
    assert set(cost["by_tuple"]) == set(opt["launch_tuple"])
    assert not any(r["shape_id"] in json.dumps(data) for r in rows)
    assert len(json.dumps(data).encode()) < 6200


def test_numeric_failure_is_shared_as_a_gate_outcome_not_a_timing():
    row = dict(target="control", mechanism="catalog/x", action="instantiate_skeleton", promote=False,
               numeric_failure={"stage":"gate2_published","mechanism":"catalog/x","knobs":{"width":8}},
               round=1,reasons=["numeric_replan","gate2_published"])
    data = roles._hw_recent(dict(details=[dict(shape="private",dims=[3])]),"control",[row])[0]
    assert data["numeric_failure"] == row["numeric_failure"]
    assert not data["measured_parent_over_trial"]
    assert not schedule.trend([row],"control",1.)["algorithm_exhausted"]


def test_source_action_with_derived_slot_uses_actual_parent_bytes():
    from agent.hip_forge_local import local_variant, loop_slots
    from optimization.hip_geometry_routing import group_shapes, variant_for
    from optimization.hip_safe_baseline import build_safe_portfolio
    port = build_safe_portfolio("swiglu_fp16_v1")
    rid = next(iter(group_shapes(port)))
    src = replace(variant_for(port,rid),primitive_id="generated_c0_body_scaffold",hip_source=LOOP)
    slot, = loop_slots(LOOP)
    locked = dict(source=src.source_sha256,regime=rid,mechanism="slot_patch/"+slot,round=2,
                  parent_bundle="live",context=dict(planner="hw_bottleneck",arm="M2"))
    reply = dict(slot_id=slot,replacement_code="a = x[j]+a;")
    changed, knobs = local_variant(src,locked,reply)
    assert changed.launch_spec == src.launch_spec and knobs["slot_id"] == slot
    assert src.hip_source == LOOP and changed.source_sha256 != src.source_sha256
    with pytest.raises(ValueError):
        local_variant(src,dict(locked,source="stale"),reply)
    with pytest.raises(ValueError):
        local_variant(src,dict(locked,context=dict(planner="m2",arm="K")),reply)
    g = dict(details=[dict(shape=r["shape_id"],dims=r["values"],grid=[1,1,1],threads=64,
                           us=9.,vs_torch=.8) for r in group_shapes(port)[rid]])
    hw.attach_profiles({"groups":{rid:g}}, {}, {})
    d = dict(stage=2,events=[],bottleneck="cu_underfilled",strategy="more_blocks",hypothesis="reuse")
    with patch.object(roles,"variant_for",return_value=src):
        body = roles.hw_coder_payload(port,locked,g,d,[],{})
    assert body["parent"]["source"] == LOOP
    assert body["only_editable_body"].strip()=="a += x[j];"


def test_continuous_failure_does_not_resubmit_a_blind_global_plan():
    from pathlib import Path
    profile = dict(ranked_tags=["cu_underfilled"],shapes=[])
    g = dict(weakest=.9,mechanisms=["catalog/v"],bottleneck_profile=profile)
    offer = dict(groups={"g":g,"h":g},stall_cooldowns={},remaining=2)
    step = dict(choice="g::catalog/v", hypothesis="retain",rank=1,stage=2,
                bottleneck="cu_underfilled",strategy="partition_work")
    state = dict(stage=2,plans=1,pending=[step],batch="first")
    history = [dict(target="g",round=1,action="instantiate_skeleton",mechanism="catalog/v",
                    statuses={"s":"gain"},blocked_by=["h"],promote=False)]
    raw = dict(rank_0=1,choice_0="catalog/v",idea_0="fix control",tag_0="cu_underfilled/more_blocks")
    with patch.object(search,"invoke",return_value=raw), patch.object(search,"save"), \
            patch.object(search,"hw_plan_payload",return_value={"compact":True}) as payload:
        actual = search.m2_decision(None,None,dict(planner="hw_bottleneck",model="test"),None,
                                    offer,history,Path("."),state)
    assert actual["choice"] == "h::catalog/v" and list(payload.call_args.args[1]) == ["h"]
    assert state["pending"][0]["batch"] == "first"
    history.append(dict(target="h",round=2,action="instantiate_skeleton",promote=True,mechanism="catalog/v"))
    with patch.object(search,"invoke",side_effect=AssertionError):
        kept = search.m2_decision(None,None,dict(planner="hw_bottleneck",model="test"),None,
                                  offer,history,Path("."),state)
    assert kept["choice"] == step["choice"] and kept["batch"] == "first"


def test_scalar_only_source_does_not_get_hypothetical_packet_savings_from_dead_width():
    group = dict(bottleneck_profile=dict(shapes=[dict(metrics={"analytical_roofline":{"terms_per_result":512}})]))
    opt = {"launch_order":["threads_per_row","vec_width"], "launch_tuple":["64/1","64/8"],
           "source_syntax":{"64/1":{"wide_types":[]},"64/8":{"wide_types":[]}}}
    estimates = roles._packet_options(group,opt,{})
    assert list(estimates["packet_by_threads_width"]) == ["64/1"]
    assert estimates["packet_by_threads_width"]["64/1"][2]==8


def test_published_numeric_feedback_keeps_only_public_dimensions_and_error_counts():
    from types import SimpleNamespace
    group = dict(details=[dict(shape="private",dims=[5,4096])])
    diagnostic = "numeric_fail " + str([dict(shape_id="private",pattern="sensitive",status="numeric_fail",
                                             bad_element_count=3,max_abs_error=2.e-5)])
    data = search.hw_numeric_feedback(group,SimpleNamespace(diagnostic=diagnostic,failed_stage="gate2_published"),
                                      "catalog/family",{"width":1})
    assert data["measured"] == [dict(dims=[5,4096],bad_element_count=3,max_abs_error=2.e-5)]
    assert "private" not in str(data) and "sensitive" not in str(data)
