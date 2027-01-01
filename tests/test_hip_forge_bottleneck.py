"""Hardware hypotheses are independent of task names and are never dynamic counter substitutes."""
import inspect
import json
import operator
import re
from unittest.mock import patch

import pytest
import torch

from agent import hip_forge_bottleneck as hw


def example(**updates):
    row = dict(dims=[32, 1024], grid=[800, 1, 1], threads=256, dynamic_lds_bytes=0,
               us=10., vs_torch=1.2, wall_iqr=.01,
               static=dict(vgpr_count=32, sgpr_count=32, group_segment_fixed_size=0,
                           private_segment_fixed_size=0, wavefront_size=64, max_flat_workgroup_size=1024,
                           vgpr_spill_count=0, sgpr_spill_count=0))
    row.update(updates)
    return row


def profile(row=None, *, work=None, pmc=None, calibration=None):
    return hw.bottleneck_profile(row or example(), work or {}, calibration or {}, pmc or {})


def labels(p):
    return {d["tag"]: d for d in p["labels"]}


def test_no_workload_dispatch_or_lookup():
    code = inspect.getsource(hw)
    assert "task_key" not in code
    assert not re.search(r"""\b[MSLD]\d\d\b|_v1['"]|startswith\(""", code)
    assert not re.search(r"""['"](?:matmul|reduce|softmax|rmsnorm|swiglu)""", code)
    assert "task_family_map" not in code
    assert hw.HARDWARE["compute_units"] == 80 and hw.HARDWARE["wavefront_size"] == 64
    assert "dispatch_floor_us" not in hw.HARDWARE


@pytest.mark.parametrize("delta,tag,action", [
    (dict(grid=[20, 1, 1]), "cu_underfilled", "more_blocks"),
    (dict(grid=[100, 1, 1]), "cu_underfilled", "more_blocks"),
    (dict(static={"sgpr_spill_count": 1}), "resource_pressure", "trim_live_state"),
    (dict(static={"private_segment_fixed_size": 16}), "resource_pressure", "trim_live_state"),
    (dict(threads=16), "sync_or_launch_bound", "pack_short_work"),
])
def test_evidence_and_actions(delta, tag, action):
    p = profile(example(**delta))
    item = labels(p)[tag]
    assert action in hw.ACTIONS[tag] and item["gap"] > 0
    assert item["evidence"]
    for e in item["evidence"]:
        assert e["source"] in {"measured", "analytical_roofline", "static_elf"}
        assert e["value"] is not None and e["value"] == p["metrics"][e["source"]][e["field"]]


def test_multiple_constraints_are_ranked_without_inventing_counters():
    row = example(grid=[2, 1, 1], threads=128)
    row["static"].update(vgpr_count=128, group_segment_fixed_size=32768, vgpr_spill_count=2)
    p = profile(row)
    assert {"cu_underfilled", "resource_pressure"} <= labels(p).keys()
    assert [i["gap"] for i in p["labels"]] == sorted([i["gap"] for i in p["labels"]], reverse=True)
    assert p["metrics"]["analytical_roofline"]["resident_waves_upper_bound"] == 4
    assert p["metrics"]["static_elf"] == row["static"]
    assert p["metrics"]["analytical_roofline"]["cu_reach_pct"] == 2.5
    assert p["metrics"]["analytical_roofline"]["tail_waste_pct"] == 97.5
    for field in ("dram_bytes", "dynamic_mmac_pct", "occupancy_pct", "arithmetic_intensity",
                  "ridge_flop_per_byte", "launch_floor_us", "l2_read_kb"):
        assert p["metrics"]["unknown"][field] is None
    assert not profile(example(static={}))["labels"]
    assert "resident_waves_upper_bound" in profile(example(static={}))["metrics"]["unknown"]
    assert "split_k" not in hw.ACTIONS["cu_underfilled"]


def test_no_reduction_split_without_precision_and_cost_evidence():
    def menu(**facts):
        return hw.action_menu(["cu_underfilled"], reduction=facts)["cu_underfilled"]
    facts = dict(precision_verified=True, parallel_merge_legal=True, axis_extent=512,
                 merge_us=3., recoverable_us=4.)
    assert "split_k" in menu(**facts)
    assert "split_k" not in menu()
    for key, value in (("parallel_merge_legal", False), ("precision_verified", False),
                       ("axis_extent", 64), ("merge_us", 4.)):
        assert "split_k" not in menu(**{**facts, key: value})


def test_empirical_roofline_and_bandwidth_and_compute():
    peaks = dict(copy_gb_s=1000., fp32_tf_s=20., launch_floor_us=2.)
    # Effective bandwidth 100 GB/s, ridge 20 FLOP/B. Logical bytes are never DRAM bytes.
    low = dict(logical_bytes=10**6, flops=10**6, arithmetic="fp32")
    high = dict(low, flops=50*10**6)
    p = profile(work=low, calibration=peaks)
    assert set(labels(p)) == {"memory_or_coalescing_bound"}
    assert "coalesce" in hw.ACTIONS["memory_or_coalescing_bound"]
    a = p["metrics"]["analytical_roofline"]
    assert (a["ridge_flop_per_byte"], a["effective_bw_pct"], a["arithmetic_intensity"]) == (20., 10., 1.)
    assert p["metrics"]["measured"]["copy_gb_s"] == 1000.
    q = profile(work=high, calibration=peaks)
    assert set(labels(q)) == {"compute_or_pipeline_bound"}
    assert "overlap" in hw.ACTIONS["compute_or_pipeline_bound"]
    assert q["metrics"]["analytical_roofline"]["effective_compute_pct"] == 25.
    assert not labels(profile(work=high, calibration={"fp16_tf_s": 130., "copy_gb_s": 1000.}))
    assert "sync_or_launch_bound" in labels(profile(example(us=3.), calibration=peaks))
    assert "memory_or_coalescing_bound" in labels(profile(work={"aligned_vec_eligible": False}))
    assert "sync_or_launch_bound" in labels(profile(example(static={"s_barrier_count": 1}, us=4.),
                                                   calibration=peaks))


def test_pmc_must_match_one_shape_and_current_graph():
    item = {"shape": "private", "graph": "new"}
    pmc = {"shape_id": "private", "graph": "new",
           "metrics": {"kernel_time_us": 13., "l2_read_kb": 9, "v_mmac_f32_count": 1000,
                       "l2_read_amplification": 1.25, "l1_stall_pct": None}}
    group = {"same_graph_initial_pmc": pmc}
    match = hw.matched_metrics(group, item)
    assert match == pmc["metrics"]
    assert hw.matched_metrics(group, dict(item, shape="other")) == {}
    assert hw.matched_metrics(group, dict(item, graph="other")) == {}
    metrics = profile(pmc=match)["metrics"]
    assert metrics["measured"]["kernel_time_us"] == 13
    assert metrics["analytical_roofline"]["l2_read_amplification"] == 1.25
    assert metrics["unknown"]["dynamic_mmac_pct"] is None
    assert metrics["unknown"]["l1_stall_pct"] is None


def test_meta_graph_counts_arithmetic_and_row_alignment_without_input_values():
    x = torch.empty((7, 33), device="meta", dtype=torch.float16)
    y = torch.empty((33, 5), device="meta", dtype=torch.float16)
    calc = hw.logical_work(lambda a, b: operator.matmul(a.float(), b.float()).half(), (x, y))
    assert calc["flops"] == 2*7*33*5 and calc["arithmetic"] == "fp32"
    assert calc["logical_bytes"] == 2*(7*33+33*5+7*5)
    assert calc["output_elements"] == 7*5
    assert calc["aligned_vec_eligible"] is False
    assert hw.logical_work(lambda a: a.float().sum(-1), (x,))["flops"] == 7*32
    assert hw.logical_work(lambda a: (a.float().square().mean(-1)+1.).rsqrt(), (x,))["flops"] == 7*(33*2+2)
    assert hw.logical_work(lambda a: torch.nn.functional.silu(a.float()), (x,))["flops"] == 4*7*33
    mystery = hw.logical_work(lambda a: torch.cosh(a), (x,))
    assert mystery["flops"] is None and mystery["logical_bytes"] == 4*7*33
    json.dumps(mystery, allow_nan=False)


def test_calibration_uses_median_of_each_full_series_and_never_configuration_peaks():
    from scripts.hip_forge_roofline import measured_rates
    raw = [
        dict(kind="launch_floor_us", units=1, samples_us=[8., 2., 4.]),
        dict(kind="copy_gb_s", units=1024000, samples_us=[2., 4., 6.]),
        dict(kind="copy_gb_s", units=2048000, samples_us=[4., 7., 1.]),
        dict(kind="fp32_tf_s", units=100000000, samples_us=[10., 8., 12.]),
    ]
    assert measured_rates(raw) == dict(launch_floor_us=4., copy_gb_s=512., fp32_tf_s=10.)
    assert measured_rates([]) == {}


def test_hardware_group_preserves_shape_specific_provenance_and_sorted_evidence():
    g = dict(details=[dict(example(), shape="a", graph="g1"),
                      dict(example(grid=[4, 1, 1]), shape="b", graph="g2")],
             same_graph_initial_pmc=dict(shape_id="b", graph="g2", metrics={"kernel_time_us": 3.}))
    hw.attach_profiles({"groups": {"group": g}}, {"a": {}, "b": {}}, {})
    p = g["bottleneck_profile"]
    assert p["ranked_tags"] == ["cu_underfilled"]
    assert p["shapes"][0]["metrics"]["unknown"]["kernel_time_us"] is None
    assert p["shapes"][1]["metrics"]["measured"]["kernel_time_us"] == 3.
    assert "shape_id" not in json.dumps(p)


def test_only_metadata_from_uniform_inputs_enters_logic(tmp_path):
    path = tmp_path / "data.pt"
    torch.save({"x": torch.empty(3, 7)}, path)
    cases = [dict(shape_id="row", pattern="uniform", file=str(path)),
             dict(shape_id="row", pattern="other", file="absent")]
    result = hw.workloads(lambda x: x.sum(-1), ("x",), cases)
    assert result["row"]["flops"] == 18
    assert result["row"]["logical_bytes"] == (3*7+3)*4
    assert str(path) not in json.dumps(result)


def test_no_extra_output_parallelism_in_single_writer_launch():
    row = example(grid=[8, 1, 1])
    p = profile(row, work={"output_elements": 8})
    assert p["metrics"]["analytical_roofline"]["additional_independent_blocks"] == 0
    assert any(e["field"] == "output_elements" and e["value"] == 8
               for e in labels(p)["cu_underfilled"]["evidence"])
    q = profile(row, work={"output_elements": 128})
    assert q["metrics"]["analytical_roofline"]["additional_independent_blocks"] == 120
    assert profile(row)["metrics"]["unknown"]["additional_independent_blocks"] is None


def test_fused_consumers_share_statistics_and_do_not_multiply_independent_work():
    x = torch.empty((128, 512), device="meta")
    work = hw.logical_work(lambda a: a * a.mean(-1, keepdim=True), (x,))
    assert work["output_elements"] == 128 * 512
    assert work["reduction_results"] == 128 and work["terms_per_result"] == 512
    p = profile(example(grid=[128, 1, 1]), work=work)
    a = p["metrics"]["analytical_roofline"]
    assert a["additional_independent_blocks"] == 0 and a["waves_per_result_estimate"] == 4
    assert "sync_or_launch_bound" not in labels(p)
    other = hw.logical_work(lambda a: a.mean(0).sum(), (x,))
    assert other["reduction_results"] is None and other["terms_per_result"] is None


def test_cross_wave_coordination_risk_requires_tiny_service_shared_state_and_a_collective():
    peaks = dict(copy_gb_s=1000., fp32_tf_s=20., launch_floor_us=2.5)
    x = torch.empty((256, 512), device="meta")
    work = hw.logical_work(lambda a: a.sum(-1), (x,))
    row = example(grid=[256, 1, 1], threads=256, dynamic_lds_bytes=32, us=14.)
    p = profile(row, work=work, calibration=peaks)
    assert p["labels"][0]["tag"] == "sync_or_launch_bound"
    assert p["metrics"]["unknown"]["s_barrier_count"] is None
    assert "memory_or_coalescing_bound" in labels(p)
    evidence = labels(p)["sync_or_launch_bound"]["evidence"]
    assert {"dynamic_lds_bytes", "waves_per_result_estimate", "launch_floor_us"} <= {e["field"] for e in evidence}
    for changed in [dict(row, threads=64), dict(row, dynamic_lds_bytes=0)]:
        assert "sync_or_launch_bound" not in labels(profile(changed, work=work, calibration=peaks))
    big = dict(work, logical_bytes=10**9)
    assert "sync_or_launch_bound" not in labels(profile(row, work=big, calibration=peaks))


def test_repeated_l2_traffic_is_an_estimate_from_matched_bytes_not_dram_utilization():
    work = hw.logical_work(lambda a: a + 1, (torch.empty((64, 128), device="meta"),))
    p = profile(work=work, pmc={"l2_read_kb":64., "l2_write_kb":32.})
    a = p["metrics"]["analytical_roofline"]
    assert a["l2_read_amplification"] == 2 and a["l2_write_amplification"] == 1
    evidence = labels(p)["memory_or_coalescing_bound"]["evidence"]
    assert {"l2_read_kb", "logical_input_bytes", "l2_read_amplification"} <= {e["field"] for e in evidence}
    assert p["metrics"]["unknown"]["dram_bytes"] is None
    assert not labels(profile(work=work, pmc={"l2_read_amplification":2.}))


def test_stride_and_row_pitch_are_independent_inputs_to_vector_eligibility():
    x = torch.empty((128, 32), device="meta")[:, ::2]
    work = hw.logical_work(lambda a: a * 3, (x,))
    assert all(p % 16 == 0 for p in work["row_pitch_bytes"])
    assert work["strided_last_axis"] is True and work["aligned_vec_eligible"] is False


def test_measured_peer_feedback_is_local_to_the_history_and_never_copies_source():
    from agent.hip_forge_roles import hw_peer_feedback
    trial = dict(round=2, target="other", graph_key="present", mechanism="catalog/family=test",
                 promote=True, timing={"private": {"median": 1.23}}, statuses={"private":"gain"},
                 bottleneck="cu_underfilled", action="instantiate_skeleton", source="forbidden",
                 attempts=[dict(proposal=dict(knobs={"threads":128},fingerprint="unused"))])
    rows = [trial, dict(trial, target="failed", promote=False), dict(trial, target="own")]
    examples = hw_peer_feedback(rows, "own")
    assert examples == [dict(group="other", round=2, mechanism="catalog/family=test",
                             tag="cu_underfilled", knobs={"threads":128}, measured_min_gain=1.23)]
    assert hw_peer_feedback([], None) == []
    assert hw_peer_feedback([dict(trial, graph_key=None)], None) == []
    assert hw_peer_feedback([dict(trial, statuses={"private":"unstable"})], None) == []
    assert "forbidden" not in json.dumps(examples)


def test_unsupported_global_accumulation_is_debugger_feedback():
    from agent.hip_forge_roles import hw_write_feedback
    with pytest.raises(ValueError, match="single writer"):
        hw_write_feedback({"kernel_body":"atomicAdd(output + j, x);"})
    with pytest.raises(ValueError, match="single writer"):
        hw_write_feedback({"replacement_code":"atomicAdd(&output[j], v);"})
    hw_write_feedback({"kernel_body":"// no atomicAdd(output, 0)\noutput[i] = y;"})
    hw_write_feedback({"action":"instantiate_skeleton"})


def test_latency_hiding_requires_real_counters_and_static_pressure():
    row = example()
    row["static"].update(vgpr_count=128)
    assert "compute_or_pipeline_bound" not in labels(profile(row))
    assert "compute_or_pipeline_bound" not in labels(profile(pmc={"l1_stall_pct": 75.}))
    d = labels(profile(row, pmc={"l1_stall_pct": 75.}))["compute_or_pipeline_bound"]
    assert {e["source"] for e in d["evidence"]} == {"measured", "analytical_roofline", "static_elf"}


def test_single_wave_per_cu_is_not_a_full_machine_even_at_full_grid_reach():
    p = profile(example(threads=64, grid=[80, 1, 1]))
    a = p["metrics"]["analytical_roofline"]
    assert a["cu_reach_pct"] == 100 and a["grid_wave_supply_pct"] == 2.5
    assert "cu_underfilled" in labels(p)
    assert "resource_pressure" not in labels(p)
    assert p["metrics"]["unknown"]["occupancy_pct"] is None


def test_relaxing_resources_cannot_add_concurrency_to_a_short_grid():
    row = example(threads=64, grid=[128,1,1])
    row["static"]["vgpr_count"] = 36
    p = profile(row)
    a = p["metrics"]["analytical_roofline"]
    assert a["resident_waves_upper_bound"] == 24
    assert a["grid_waves_per_cu"] == a["concurrent_waves_per_cu_cap"] == 1.6
    assert a["resource_relief_waves_per_cu"] == 0 and a["limiting_resource"] == "grid"
    assert "resource_relief_waves_per_cu" in {e["field"] for e in labels(p)["cu_underfilled"]["evidence"]}
    assert p["metrics"]["unknown"]["occupancy_pct"] is None
    many = profile(dict(row,grid=[4096,1,1]))["metrics"]["analytical_roofline"]
    assert many["grid_waves_per_cu"] == 51.2
    assert many["concurrent_waves_per_cu_cap"] == 24 and many["resource_relief_waves_per_cu"] == 16
    assert many["limiting_resource"] == "vgpr"
    missing = profile(dict(row,static={}))
    assert missing["metrics"]["unknown"]["resource_relief_waves_per_cu"] is None


def test_grid_ceiling_rounds_whole_blocks_and_preserves_spill_evidence():
    row = example(threads=384, grid=[400,1,1])
    row["static"].update(vgpr_count=80, sgpr_spill_count=1)
    p = profile(row)
    a = p["metrics"]["analytical_roofline"]
    assert a["concurrent_waves_per_cu_cap"] == 12
    assert a["resource_relief_waves_per_cu"] == 18
    assert "resource_pressure" in labels(p)
    row["grid"] = [1600,1,1]
    assert profile(row)["metrics"]["analytical_roofline"]["resource_relief_waves_per_cu"] == 24


def test_selected_physical_action_belongs_to_tag_and_does_not_choose_implementation():
    from agent.hip_forge_roles import m2_schema, m2_steps
    g = {"weakest":1., "mechanisms":["catalog/family=a","custom_hip_patch","slot_patch/CORE"],
         "bottleneck_profile":{"ranked_tags":["cu_underfilled","resource_pressure"]}}
    spec = m2_schema({"g":g}, hardware=True)["properties"]
    assert set(spec["tag_0"]["enum"]) == {k+"/"+v for k in g["bottleneck_profile"]["ranked_tags"]
                                         for v in hw.ACTIONS[k]}
    for choice in g["mechanisms"]:
        reply = dict(rank_0=1, tag_0="cu_underfilled/partition_work", choice_0=choice, idea_0="Improve mapping")
        d, = m2_steps({"g":g}, reply, stage=1, hardware=True)
        assert d["bottleneck"]=="cu_underfilled" and d["strategy"]=="partition_work"
        assert d["choice"]=="g::"+choice
    g["bottleneck_profile"]["ranked_tags"] = []
    assert m2_schema({"g":g},hardware=True)["properties"]["tag_0"]["enum"] == ["unknown/inspect"]


def test_tiny_work_has_a_small_absolute_gap_even_at_near_zero_logical_bandwidth():
    peaks = dict(copy_gb_s=1000., fp32_tf_s=20., launch_floor_us=3.)
    work = dict(logical_bytes=512, flops=256, arithmetic="fp32")
    p = profile(example(us=3.25), work=work, calibration=peaks)
    a = p["metrics"]["analytical_roofline"]
    assert a["effective_bw_pct"] < 1
    assert a["roofline_service_us"] == 3 and a["wall_gap_us"] == .25
    assert p["labels"][0]["tag"] == "sync_or_launch_bound"
    assert "wall_gap_us" in profile(work=work)["metrics"]["unknown"]
    q = profile(example(us=10.), work=dict(work, flops=160000000), calibration=peaks)
    assert q["metrics"]["analytical_roofline"]["wall_gap_us"] == 2.


def test_physical_pmc_fields_match_raw_percentages_and_dispatch():
    text = ('kernel-name:"entry"\n grid size             256\n work group size       64\n'
            ' kernel time            0.000011(s)\n processed ALU instructions   21.1(%)\n'
            ' shared memory bank conflict      0.0(%)\n L1 cache unit is active   15.2(%)\n')
    call = dict(symbol="entry", grid=[4, 1, 1], block=[64, 1, 1])
    raw = hw.pmc_extras(text, call, 11.)
    assert raw == {"processed_alu_instructions_pct":21.1, "lds_bank_conflict_pct":0., "l1_active_pct":15.2}
    assert hw.pmc_extras(text, dict(call, symbol="other"), 11.) == {}
    assert hw.pmc_extras(text, dict(call, grid=[2,1,1]), 11.) == {}
    assert hw.pmc_extras(text, call, 12.) == {}
    fields = profile(pmc=raw)["metrics"]
    assert fields["measured"]["processed_alu_instructions_pct"] == 21.1
    assert fields["unknown"]["dynamic_mmac_pct"] is None
    assert fields["unknown"]["l2_write_stall_pct"] is None


def test_compact_context_retains_exact_sources_without_repeating_constants():
    from agent import hip_forge_roles as roles
    from copy import deepcopy
    p = profile(calibration={"launch_floor_us": 2.})
    q = profile(example(us=7.), pmc={"kernel_time_us": 4.}, calibration={"launch_floor_us": 2.})
    raw = roles._hw_profile(dict(bottleneck_profile=dict(shapes=[p,q], ranked_tags=[])))
    compact = deepcopy(raw)
    common = roles.share_hw_fields([compact])
    assert common["measured"]["launch_floor_us"] == 2.
    assert common["unknown"]["occupancy_pct"] is None
    assert "kernel_time_us" not in common.get("unknown", {})
    for old, new in zip(raw["shapes"], compact["shapes"]):
        for source in ("measured", "analytical_roofline", "static_elf", "unknown"):
            assert old[source] == {**common.get(source,{}), **new.get(source,{})}
    assert len(json.dumps([common,compact])) < len(json.dumps(raw))


def test_group_table_preserves_provenance_evidence_and_missing_counters():
    from copy import deepcopy
    from agent import hip_forge_roles as roles
    data = []
    for i in range(10):
        p = profile(example(grid=[10+i, 1, 1], us=4+i),
                    work={"logical_bytes": 1000*(i+1), "flops": 3000*(i+1), "arithmetic": "fp32"},
                    calibration={"copy_gb_s": 900., "fp32_tf_s": 20., "launch_floor_us": 2.},
                    pmc={"l2_hit_pct": 12.34} if i == 2 else {})
        data.append(roles._hw_profile(dict(bottleneck_profile=dict(shapes=[p], ranked_tags=list(labels(p))))))
    compact = deepcopy(data)
    keys = roles.hw_tables(compact)
    assert len(json.dumps([keys,compact])) < .6*len(json.dumps(data))
    for a, b in zip(data, compact):
        before, after = a["shapes"][0], b["shapes"][0]
        for kind in ("static_elf","analytical_roofline","measured","unknown"):
            fields = after.get(kind, {})
            if isinstance(fields, list):
                fields = dict(zip(keys["metric_columns"][kind], fields, strict=True))
            assert before[kind] == {**keys["common_metrics"][kind], **fields}
        assert before["labels"] == [dict(keys["label_evidence"][item["ref"]], gap=item["gap"])
                                    for item in after["labels"]]
        assert after["dims"] == before["dims"]


def test_prior_invalid_combo_and_repair_do_not_reappear_in_hw_action_grammar():
    from agent.hip_forge_search import hw_launch_options
    from agent.hip_forge_actions import decode_proposal, proposal_schema
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for
    key, mech = "residual_rmsnorm_v1", "catalog/cache_mode=half_regs"
    p = build_safe_portfolio(key)
    rid = next(iter(group_shapes(p)))
    locked = dict(regime=rid, source=variant_for(p,rid).source_sha256, parent_bundle="current",
                  round=1, mechanism=mech)
    prior = dict(threads_per_row=64, rows_per_block=2, vec_width=8, cache_mode="half_regs")
    rejected = dict(prior, threads_per_row=128, rows_per_block=2)
    spec, options = hw_launch_options(p, locked, proposal_schema(key,mech,"test"), [rejected],
                                      [{"mechanism":mech,"knobs":prior}], tag="test", attempt=1)
    assert options["launch_order"] and spec["properties"]["launch_tuple"]["enum"]
    for item in options["launch_tuple"]:
        proposal = decode_proposal({"launch_tuple":item, "cache_mode":"half_regs"}, options)
        assert proposal not in (rejected, prior)
        assert proposal["rows_per_block"] == 1 or proposal["threads_per_row"] == 64


def test_refine_significant_roofline_gap_above_existing_speed_target():
    from agent.hip_forge_schedule import hw_groups
    peaks = dict(copy_gb_s=1000., fp32_tf_s=20., launch_floor_us=3.)
    work = dict(logical_bytes=512, flops=256, arithmetic="fp32")
    groups = {}
    for name, us in (("large_gap", 12.), ("close_to_floor", 3.25)):
        g = dict(weakest=3., mechanisms=["custom_hip_patch"], details=[dict(example(us=us),shape=name)])
        hw.attach_profiles({"groups":{name:g}}, {name:work}, peaks)
        groups[name] = g
    selected = hw_groups(groups, [], stage=2)
    assert list(selected) == ["large_gap"]
    assert "roofline_headroom" in selected["large_gap"]["events"]


def test_small_catalog_exposes_legal_launch_geometry_without_timing_or_winners():
    from agent.hip_forge_search import hw_launch_options
    from agent.hip_forge_actions import actions, decode_proposal, proposal_schema
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for
    p = build_safe_portfolio("residual_rmsnorm_v1")
    rid = next(iter(group_shapes(p)))
    mech = actions(p, "M2")[rid][0]
    locked = dict(regime=rid, source=variant_for(p,rid).source_sha256, parent_bundle="current",
                  round=1, mechanism=mech)
    base = proposal_schema(p.task_key, mech, "x")
    with patch("agent.hip_forge_search.run_challenge", side_effect=AssertionError), \
         patch("agent.hip_forge_search.evaluate", side_effect=AssertionError):
        spec, opt = hw_launch_options(p, locked, base, [], (), tag="x", attempt=0)
    assert len(opt["launch_tuple"]) > 2 and "analytical_roofline" in opt
    assert set(opt["launch_tuple"]) == set(spec["properties"]["launch_tuple"]["enum"])
    assert set(opt["analytical_roofline"]["by_tuple"]) == set(opt["launch_tuple"])
    for packet in opt["launch_tuple"]:
        params = decode_proposal({"launch_tuple":packet}, opt)
        assert params["rows_per_block"] == 1 or params["threads_per_row"] == 64
        assert opt["analytical_roofline"]["by_tuple"][packet][0] == params["threads_per_row"]*params["rows_per_block"]
    assert "winner" not in json.dumps(opt) and "measured" not in json.dumps(opt)


def test_judge_sees_reachable_grid_ranges_without_performance_ranking_or_compilation():
    from agent.hip_forge_search import hw_grid_ranges, hw_launch_options
    from agent.hip_forge_actions import actions, proposal_schema
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for
    p = build_safe_portfolio("swiglu_fp16_v1")
    rid = next(iter(group_shapes(p)))
    choices = actions(p, "M2")[rid]
    locked = dict(regime=rid, source=variant_for(p, rid).source_sha256, round=1, parent_bundle="current")
    with patch("agent.hip_forge_search.evaluate", side_effect=AssertionError), \
         patch("agent.hip_forge_search.run_challenge", side_effect=AssertionError):
        ranges = hw_grid_ranges(p, locked, choices, [])
    assert ranges and ranges.keys() == {m for m in choices if m.startswith("catalog/")}
    for key, bounds in ranges.items():
        _, opt = hw_launch_options(p, dict(locked,mechanism=key), proposal_schema(p.task_key,key,"probe"),
                                   [], [], tag="probe", attempt=0)
        blocks = [v[1] for v in opt["analytical_roofline"]["by_tuple"].values()]
        assert bounds == [[min(ns),max(ns)] for ns in zip(*blocks, strict=True)]
    assert not any(k in json.dumps(ranges) for k in ("winner","speedup","measured","score"))
    big = build_safe_portfolio("matmul_v1")
    group = next(iter(group_shapes(big)))
    assert hw_grid_ranges(big, dict(locked,regime=group,source=variant_for(big,group).source_sha256),
                          actions(big, "M2")[group], []) == {}


def test_trial_feedback_exposes_actual_grid_direction_without_private_row_keys():
    from agent.hip_forge_roles import _hw_recent
    group = dict(details=[dict(shape="local",dims=[3,256])])
    trial = dict(round=2, target="g", strategy="more_blocks", action="instantiate_skeleton",
                 mechanism="catalog/mapping=compact", promote=False, reasons=["loss"],
                 measured_launch={"local":{"grid":[[12,1,1],[3,1,1]],"block":[[128,1,1],[128,1,1]]}})
    feedback = _hw_recent(group, "g", [trial])[0]
    assert feedback["strategy"] == "more_blocks"
    assert feedback["measured_launch"] == list(trial["measured_launch"].values())
    assert "local" not in json.dumps(feedback)


def test_unrelated_hardware_signal_preserves_other_pending_hypotheses():
    from agent.hip_forge_search import m2_decision
    profile = dict(ranked_tags=["cu_underfilled"],shapes=[])
    g = dict(weakest=.5,mechanisms=["custom_hip_patch"],bottleneck_profile=profile)
    offer = dict(groups={"g":g,"h":g},stall_cooldowns={"h":{"old":"repeat_stall"}},remaining=2)
    plan = [dict(choice=rid+"::custom_hip_patch", hypothesis="remap",rank=i,stage=2,
                 bottleneck="cu_underfilled",strategy="partition_work") for i,rid in enumerate(("h","g"),1)]
    state = dict(stage=2,plans=1,pending=plan,batch="same")
    with patch("agent.hip_forge_search.invoke",side_effect=AssertionError):
        step=m2_decision(None,None,dict(planner="hw_bottleneck"),None,offer,[],None,state)
    assert step["choice"]=="g::custom_hip_patch" and step["batch"]=="same"
    assert state["pending"] == []


def test_recent_feedback_retains_static_resource_deltas_and_actual_failed_stage():
    from agent.hip_forge_roles import _hw_recent
    group = {"details":[{"shape":"private"}]}
    rows = [dict(round=1,target="g",mechanism="custom_hip_patch",promote=False,
                 reasons=["private:current:loss"],attempts=[dict(stage="gate1_compile")],
                 isa_delta={"private":{"static_before":{"vgpr_count": 32}, "static_after":{"vgpr_count":64}}})]
    result = _hw_recent(group,"g",rows)[0]
    assert result["static_elf_changes"] == [{"vgpr_count":[32,64]}]
    assert "private" not in json.dumps(result)


def test_source_failure_memory_distinguishes_prior_idea_from_observed_image_and_launch():
    from agent.hip_forge_roles import _hw_recent
    group = {"details":[{"shape":"private","dims":[256,512]}]}
    trial = dict(round=3, target="g", mechanism="custom_hip_patch", promote=False,
                 action="custom_hip_patch", intent="Test wider loads for private", source="do not forward",
                 reasons=["private:current:flat"], isa_delta={"private":{"same_launch":True,"same_text":False}})
    r = _hw_recent(group, "g", [trial])[0]
    assert r["prior_hypothesis"] == "Test wider loads for [256, 512]"
    assert r["static_elf_identity_confirmed"] == [False] and r["measured_launch_changed"] == [False]
    assert "private" not in json.dumps(r) and "do not forward" not in json.dumps(r)
    failed = _hw_recent(group, "g", [dict(trial, isa_delta={})])[0]
    assert "static_elf_identity_confirmed" not in failed and "measured_launch_changed" not in failed


def test_explicit_planner_pair_shares_local_origin_caps_and_rejects_missing_c0(tmp_path):
    from agent.hip_forge_protocol import cohort, plan, stem
    from agent.hip_forge_generation import digest, save
    root = tmp_path / "independent" / "repo"
    key = "swiglu_fp16_v1"
    config = cohort()
    place = config["tasks"][key]
    prefix = stem(key, 0)
    panel = root.parent / "observations/q07"
    origin = panel / (prefix+"origin")
    args = dict(task=key, index=0, experiment="search", arm="M2", mode="body", max_tokens=4096,
                card=place["card"], start=origin, profile_initial=False, commit="fresh",
                safety=tmp_path / place["safety"])
    details = dict(task_key=key, index=0, seed=1, pci=place["pci"], cohort=digest(config), commit="fresh")
    record = dict(context=details, within_budget=True, initial=dict(autonomous=True, origin="C0"))
    with patch("agent.hip_forge_protocol.private_draws", return_value=[1, 2, 3]):
        save(origin / "result.json", record)
        def get(which, suffix, **opts):
            return plan(dict({**args, "planner": which, "out": panel / (prefix+suffix)}, **opts), root)
        old = get("m2", "M2")
        new = get("hw_bottleneck", "HW")
        assert new["allowances"] == old["allowances"] and old["start"] == new["start"]
        for opts in [dict(arm="K"), dict(start=panel / (prefix+"M2")), dict(card=0)]:
            with pytest.raises(ValueError):
                get("hw_bottleneck", "HW", **opts)
        with pytest.raises(ValueError):
            get("hw_bottleneck", "M2")
        with pytest.raises(ValueError):
            get(None, "M2")
        with patch("agent.hip_forge_protocol.read", return_value=dict(record, initial=dict(autonomous=False, origin="B"))), \
             patch("agent.hip_forge_protocol.cohort", return_value=config), pytest.raises(ValueError):
            get("hw_bottleneck", "HW")


@pytest.mark.parametrize("key", ["matmul_v1", "reduce_sum_v1", "swiglu_fp16_v1", "residual_rmsnorm_v1"])
def test_independent_current_source_hardware_payload_and_judge_choice(key):
    from agent import hip_forge_roles as roles
    from agent import hip_forge_schedule as schedule
    from agent.hip_forge_actions import actions, proposal_schema
    from agent.hip_forge_search import m2_decision
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes, variant_for

    p = build_safe_portfolio(key)
    members = group_shapes(p)
    menu = actions(p, "M2")
    groups = {rid: dict(details=[dict(example(grid=[16, 1, 1]), shape=x["shape_id"], dims=x["values"],
                                    graph="g") for x in rows], weakest=.7,
                        implementation="live", visits=0, mechanisms=menu[rid]) for rid, rows in members.items()}
    offer = {"groups": groups, "remaining": 12, "stall_cooldowns": {}, "parent_bundle":"current"}
    hw.attach_profiles(offer, {}, {})
    rid = next(iter(groups))
    groups[rid]["mechanisms"].append("slot_patch/EDIT")
    failures = [dict(round=i, target=rid, action="instantiate_skeleton", mechanism=menu[rid][0],
                     promote=False, reasons=["repair_exhausted"], attempts=[]) for i in (1, 2)]
    active = schedule.hw_groups(groups, failures, stage=2)
    assert "two_parameter_misses" in active[rid]["events"]
    assert set(active[rid]["mechanisms"]) == set(menu[rid])
    assert not any("masked_b_stride" in g["events"] for g in active.values())
    with patch.object(roles, "m2_costs", side_effect=AssertionError), \
         patch("agent.hip_forge_search.m2_groups", side_effect=AssertionError), \
         patch("agent.hip_forge_search.invoke") as invoke, patch("agent.hip_forge_search.save"):
        raw = {}
        for i, _ in enumerate(groups):
            raw.update({f"rank_{i}":len(groups)-i, f"idea_{i}":"Edit thread mapping",
                        f"tag_{i}":"cu_underfilled/more_blocks", f"choice_{i}":"custom_hip_patch"})
        invoke.return_value = raw
        context = dict(arm="M2", planner="hw_bottleneck", model="test", task_key=key)
        state = dict(stage=1, plans=0, pending=[])
        from pathlib import Path
        d = m2_decision(None, None, context, p, offer, [], Path("."), state)
        judge = invoke.call_args.kwargs["payload"]
        assert d["choice"] == judge["groups"][-1]["group"]+"::custom_hip_patch"
        assert d["bottleneck"] == "cu_underfilled"
        assert d["strategy"] == "more_blocks"
        assert judge["sources"] and "more_blocks" in judge["actions"]["cu_underfilled"]
        assert judge["catalog_knobs"]
        for row in judge["groups"]:
            if "analytical_roofline" in row:
                forecast = row["analytical_roofline"]["untried_grid_blocks_min_max"]
                assert forecast and set(forecast) <= set(row["choices"])
                assert all(len(bounds) == len(row["bottleneck_profile"]["shapes"]) for bounds in forecast.values())
        assert judge["contract"]["output_initialization"] == "unspecified"
        assert judge["contract"]["partial_merge"] == "unavailable"
        expected = proposal_schema(key, menu[rid][0], "ticket")["properties"]
        assert set(expected) - {"steps","risk","action","ticket"} <= set(judge["catalog_knobs"])
        assert "atomic" in roles.HW_PLAN.lower()
        assert "atomic" in roles.HW_CODE.lower()
        assert "custom_hip_patch" in judge["groups"][0]["choices"]
        assert judge["common_metrics"]["static_elf"]["vgpr_count"] == 32
        assert len(json.dumps(judge).encode()) < 59000
        locked = {"context":context, "regime":rid, "mechanism":menu[rid][0]}
        problem = {"stage":"gate1_compile", "diagnostic":"error "+members[rid][0]["shape_id"]}
        spec = proposal_schema(key, menu[rid][0], "ticket")
        coder = roles.hw_coder_payload(p, locked, groups[rid], d, failures, spec, problem)
        assert coder["intent"]["strategy"] == "more_blocks"
        assert coder["parent"]["source"] == variant_for(p,rid).hip_source
        assert coder["last_stall_reason"][rid] == "repair_stall"
        assert coder["knobs"] and coder["current_failure"]["stage"] == "gate1_compile"
        for body in (judge, coder):
            text = json.dumps(body)
            assert not re.search(r"\b[MSLD]\d\d\b", text)
            for token in ("tradeoffs", "accumulation_comparison", "tile_cost", "masked_b_stride",
                          "task_key", "row_cost", "retile_with_b_order"):
                assert token not in text
            assert "tried_knobs_by_target" in body and "last_stall_reason" in body
