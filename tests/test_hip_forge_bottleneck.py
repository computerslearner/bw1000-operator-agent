"""Hardware hypotheses are independent of task names and are never dynamic counter substitutes."""
import inspect
import json
import operator
import re

import pytest
import torch

from agent import hip_forge_bottleneck as hw


def example(**updates):
    row = dict(dims=[32, 1024], grid=[160, 1, 1], threads=256, dynamic_lds_bytes=0,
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


def test_latency_hiding_requires_real_counters_and_static_pressure():
    row = example()
    row["static"].update(vgpr_count=128)
    assert "compute_or_pipeline_bound" not in labels(profile(row))
    assert "compute_or_pipeline_bound" not in labels(profile(pmc={"l1_stall_pct": 75.}))
    d = labels(profile(row, pmc={"l1_stall_pct": 75.}))["compute_or_pipeline_bound"]
    assert {e["source"] for e in d["evidence"]} == {"measured", "analytical_roofline", "static_elf"}
