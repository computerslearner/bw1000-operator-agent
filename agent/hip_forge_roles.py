"""Q06a. Build each request from one live decision and reject stale handoffs."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import read, require, sha
from agent.hip_forge_schedule import (
    GFX936_CUS, MASKED_B_SLOT, StopBudget, m2_experience, m2_knobs, stall_reason,
)
from agent.hip_skeleton_agent import validate_xgrammar_schema
from optimization.hip_forge_gates import NOISE
from optimization.hip_geometry_routing import group_shapes, variant_for

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
JUDGE = (
    "You are the Judge for one gfx936 HIP optimization round. Select one exact choice from "
    "the available group::mechanism pairs. Each choice binds the evidence of that group only. "
    "Use measured full-call wall time, worst shape, coverage, recent mixed results, cost and "
    "hardware facts. Inspect the attention list before deciding. A ratio below 1 means slower than "
    "PyTorch. Target untried slow groups first, especially large positive excess_us. Do not spend "
    "early rounds on fast shapes when slow calls dominate. Where prior attempts failed, distinguish "
    "numerical failures, device-equivalent proposals and timing variability. Adapt the mechanism "
    "to the failure. Do not repeat any tried_knobs_by_target entry. Use last_stall_reason to "
    "change the hypothesis without treating a duplicate or failed repair as timing evidence. "
    "Then consider unexplored groups and "
    "actionable bottlenecks. Explain one alternative and why it waits. Propose a falsifiable "
    "implementation hypothesis, its scope and a stopping test. Do not assume a fixed schedule. "
    "Logical bandwidth and compute estimates are not measured hardware counters. Never invent "
    "profiles or change the math. You cannot approve promotion. At most 25 words per text field."
)


def enum(values):
    values = list(values)
    require(values and len(set(values)) == len(values), "empty or duplicate menu")
    return {"type": "string", "enum": values}


def schema(props):
    spec = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    require(not validate_xgrammar_schema(spec), "bad model schema")
    return spec


def validate(record, spec):
    if set(spec)=={"anyOf"}:
        from agent.hip_forge_model import check_schema
        return check_schema(record,spec)
    props = spec["properties"]
    require(isinstance(record, dict) and record.keys() == props.keys(), "missing or extra response fields")
    for key, sub in props.items():
        value = record[key]
        require(type(value) is {"integer": int, "string": str}[sub["type"]], f"wrong type for {key}")
        require("enum" not in sub or value in sub["enum"], f"out of range: {key}")
    return record


class ModelFailure(RuntimeError):
    """A charged transport or decoding error is never a kernel repair opportunity."""


def invoke(transport, ledger, *, role, prompt, payload, spec, folder: Path, limit, model):
    from agent.hip_forge_model import FormatError, correction
    try:
        return _once(transport, ledger, role=role, prompt=prompt, payload=payload, spec=spec,
                     folder=folder, limit=limit, model=model)
    except FormatError:
        try:
            repair = correction(folder)
        except FormatError as exc:
            raise ModelFailure("malformed_response") from exc
        return _once(transport, ledger, role=repair["role"], prompt=repair["system_prompt"],
                     payload=repair["user_payload"], spec=spec, folder=repair["receipt_dir"],
                     limit=repair["max_tokens"], model=model, correcting=True)


def _once(transport, ledger, *, role, prompt, payload, spec, folder, limit, model, correcting=False):
    from agent.hip_forge_model import FormatError
    # Upper bound for byte fallback tokenization of the user and system parts.
    size = len(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()) + len(prompt.encode())
    if ledger.thinking is not None:
        from agent.hip_forge_usage import COMPLETION_CAP, request_thinking
        if request_thinking(ledger.thinking, role, spec, payload) == "on":
            # Leave room for the long request and the existing independent terminal reload.
            ledger.ensure(seconds=600)
            limit = COMPLETION_CAP
        else:
            limit = min(COMPLETION_CAP, 12288 if role in ("coder","debugger","single_agent") else limit + 4096)
    if size + limit + 512 > 64000:
        raise StopBudget("context_limit")
    ledger.ensure(requests=1, tokens=limit if ledger.thinking is not None else size + limit + 512)
    ledger.requests += 1
    before = time.monotonic()
    response = None
    try:
        response = transport.invoke(role=role, system_prompt=prompt, user_payload=payload, schema=spec,
                                    receipt_dir=folder, max_tokens=limit)
    except (OSError, TimeoutError, RuntimeError, KeyError, IndexError, TypeError, ValueError) as exc:
        if isinstance(exc, FormatError) and not correcting:
            raise
        category = ("truncated" if "truncated" in str(exc) else
                    "service_error" if isinstance(exc, (OSError, RuntimeError)) else "malformed_response")
        raise ModelFailure(category) from exc
    finally:
        state_path = folder / "request-state.json"
        state = read(state_path) if state_path.is_file() else {}
        ledger.charge(state)
        save(folder / "call.json", {"role": role, "payload": digest(payload), "schema": digest(spec),
                                    "prompt": digest(prompt), "seconds": time.monotonic() - before,
                                    "ledger": ledger.snapshot()})
    ledger.ensure()
    raw = read(folder / "response.json")
    require(raw["model"] == state["model"] == model and state["status"] == "complete"
            and state["request_sha256"] == sha(folder / "request.json")
            and state["response_sha256"] == sha(folder / "response.json")
            and raw["choices"][0]["finish_reason"] == "stop", "incomplete model receipt")
    try:
        return validate(response.parsed, spec)
    except ValueError as exc:
        raise ModelFailure("invalid_schema") from exc


def choices(groups):
    return [f"{rid}::{mech}" for rid, group in sorted(groups.items()) for mech in group["mechanisms"]]


def judge_schema(groups):
    return schema({"choice": enum(choices(groups)), "hypothesis": STRING, "evidence_used": STRING,
                   "scope": STRING, "falsifier": STRING, "alternative": STRING})


M2_PLAN = (
    "You are the planning Judge on gfx936 (80 CUs, wave64, 64 KiB LDS). One batch, one choice per "
    "numbered group, rank 1 first. Return rank_i, choice_i, idea_i for every index i starting at 0. "
    "Indices are presentation order only. Rank independently. Use distinct ranks and a testable "
    "hypothesis under 18 words. Resolve controls blocking other real gains. A slow incumbent with "
    "high relative wall_iqr can stall unrelated promotions. Prioritize stabilizing it early with "
    "a different execution strategy. Spread alone never proves a win. Compare different approaches "
    "where row widths or grid sizes differ. Prefer slow broad groups, then high "
    "full-call gap_us_to_1_5. Stage 1 covers the catalog once per group. Stage 2 responds to fresh evidence. "
    "Prefer a supported split when a real local gain conflicts with other shapes. Explore untried "
    "catalog organizations before costly full rewrites. Use a slot or custom HIP only to address an "
    "identified limitation. Never repeat a failed implementation or claim a gain before measurement. "
    "Other groups' wins are within-run hints only. No shape IDs or exact-size routing."
)


def m2_order(groups):
    """Present unresolved interactions and actual geometric performance gaps before easy work."""
    def priority(rid):
        group = groups[rid]
        focused = {"split_available", "masked_b_stride"}.intersection(
            group.get("events", ()))
        deficit = sum(max(0., math.log(1.5 / max(1e-9, row["vs_torch"]))) for row in group["details"])
        risk = max((row.get("wall_iqr", 0.) for row in group["details"] if row["vs_torch"] < 1.5),
                   default=0.)
        return (-len(group.get("unblocks", ())), -bool(focused), -max(0., risk - NOISE),
                -deficit, group["weakest"], rid)
    return sorted(groups, key=priority)


def m2_choices(group):
    """Put actionable evidence first. Keep all legal alternatives for the Judge."""
    return sorted(group["mechanisms"], key=lambda m: (
        0 if m.startswith("split/") else 1 if m == MASKED_B_SLOT else 2))


def bind_edits(group, bodies):
    """Joint route grammar names an actual operation, never an arbitrary line in the file."""
    from agent.hip_forge_local import edit_anchors
    sites = {m: edit_anchors(body) for m, body in bodies.items() if body}
    expanded = []
    for route in group["routes"]:
        mechanism = route.split("|", 1)[1]
        if mechanism.startswith("slot_patch/"):
            expanded.extend(route+"|"+key for key in sites.get(mechanism, {}))
        else:
            expanded.append(route)
    group.update(routes=expanded, edit_sites=sites)


def m2_schema(groups, *, hardware=False):
    fields = {}
    for i, rid in enumerate(sorted(groups) if hardware else m2_order(groups)):
        fields[f"rank_{i}"] = {"type": "integer", "enum": list(range(1, len(groups)+1))}
        if hardware and groups[rid].get("routes"):
            fields[f"route_{i}"] = enum(groups[rid]["routes"])
            fields[f"idea_{i}"] = STRING
            continue
        if hardware:
            from agent.hip_forge_bottleneck import action_menu
            menu = action_menu(groups[rid]["bottleneck_profile"]["ranked_tags"])
            fields[f"tag_{i}"] = enum([tag+"/"+strategy for tag in menu for strategy in menu[tag]]
                                      or ["unknown/inspect"])
        fields[f"choice_{i}"] = enum(groups[rid]["mechanisms"] if hardware else m2_choices(groups[rid]))
        fields[f"idea_{i}"] = STRING
    return schema(fields)


def m2_steps(groups, raw, *, stage, hardware=False):
    """Ranks order groups, never substitute a different target for a hypothesis."""
    validate(raw, m2_schema(groups, hardware=hardware))
    steps = []
    for i, rid in enumerate(sorted(groups) if hardware else m2_order(groups)):
        hypothesis = raw[f"idea_{i}"].strip()
        require(hypothesis, "missing group hypothesis")
        joint = hardware and groups[rid].get("routes")
        if joint:
            tag, choice, *site = raw[f"route_{i}"].split("|")
        else:
            choice = raw[f"choice_{i}"]
        steps.append({"choice": rid + "::" + choice, "hypothesis": hypothesis,
                      "rank": raw[f"rank_{i}"], "stage": stage,
                      "falsifier": "No direct full-call gain while preserving all affected branches."})
        if hardware:
            steps[-1]["bottleneck"], steps[-1]["strategy"] = (tag if joint else raw[f"tag_{i}"]).split("/")
            if joint:
                steps[-1]["route"] = raw[f"route_{i}"]
                if site:
                    steps[-1]["edit_anchor"] = groups[rid]["edit_sites"][choice][site[0]]
    return sorted(steps, key=lambda r: (r["rank"], groups[target_of(r["choice"])[0]]["weakest"]))


def m2_geometry(group):
    rows = []
    for r in group["details"]:
        row = {k: r[k] for k in ("dims", "us", "wall_iqr", "vs_torch", "grid", "threads", "logical_GB_s",
                                  "logical_TF_s") if k in r}
        resources = r.get("static", {})
        row.update(vgpr=resources.get("vgpr_count"), spills=resources.get("vgpr_spill_count"),
                   static_lds=resources.get("group_segment_fixed_size"))
        rows.append(row)
    return rows


def m2_tiles(group, knobs):
    """Show geometric costs for every legal tile extent, without a ranking or historical times."""
    table = []
    for bm in knobs["bm"]:
        for bn in knobs["bn"]:
            blocks, useful = [], []
            for row in group["details"]:
                m, n, _ = row["dims"]
                count = math.ceil(m / bm) * math.ceil(n / bn)
                blocks.append(count)
                useful.append(100 * m * n / (count * bm * bn))
            reach = min(1., min(blocks) / GFX936_CUS)
            # A full tile does 2*bm*bn flops per K and loads 2*(bm+bn) FP16 bytes.
            table.append([bm, bn, min(blocks), round(min(useful), 1),
                          round(100 * reach, 1), round(bm * bn / (bm + bn), 2)])
    return {"columns": ["bm", "bn", "min_blocks", "min_useful_output_pct",
                        "min_CU_reach_pct", "full_tile_flops_per_input_byte"], "rows": table,
            "tradeoff": "One block runs on one CU. More waves in a block cannot reach idle CUs. "
                        "For mixed grids, avoid starving the smaller grid to maximize reuse in the larger. "
                        "Balance CU reach, useful output and reuse with a single tile for the entire group."}


def m2_installed(history, rid):
    """A failed comparison never replaces the live parent, even after it leaves recent history."""
    for row in reversed(history):
        if row.get("target") != rid or not row.get("promote"):
            continue
        if row.get("mechanism") == MASKED_B_SLOT:
            continue  # The slot kept the existing tile and launch.
        return {"round": row["round"], "mechanism": row["mechanism"], "knobs": m2_knobs(row)}
    return {"round": 0, "mechanism": "C0"}


def wave_launch(knobs):
    waves = knobs["threads_per_row"] // 64
    return f"{waves}w/{knobs['rows_per_block']}r/{knobs['vec_width']}h"


def residual_launch(history, rid):
    # Use only the currently installed residual algorithm of this exact group.
    installed = m2_installed(history, rid)
    if installed["mechanism"] in ("catalog/accum_mode=bounded_split_fp32",
                                  "catalog/accum_mode=compensated_fp32"):
        return wave_launch(installed["knobs"])
    return None


def m2_row_costs(group, knobs):
    """Expose the grid vs load-parallelism tradeoff without choosing a launch."""
    dims = [r["dims"] for r in group["details"]]
    counts = [n // 8 for _, n in dims if n % 8 == 0]
    packets = []
    if counts:
        for t in knobs["threads_per_row"]:
            active = min(n / (t * math.ceil(n / t)) for n in counts)
            packets.append([t // 64, round(100 * active, 1), math.ceil(max(counts) / t)])
    return {"grid_min": [[r, math.ceil(min(m for m, _ in dims) / r)] for r in knobs["rows_per_block"]],
            "packet_cost": packets,
            "units": "r,min_blocks | aligned 8h only: w,min_active_pct,max_loads_per_lane"}


def m2_costs(task):
    """Executable semantics and tradeoffs only, independent of all historical runs."""
    if task.startswith("matmul"):
        direct = (" kmajor_f16 loads two adjacent packed planes and avoids FP32 operand conversion "
                  "for a 16-deep MMAC. Compare extra fragment reads against fewer instructions."
                  if task == "matmul_v1" else "")
        return (
            "GEMM: grid=ceil(M/bm)*ceil(N/bn). Balance 80-CU fill and tile reuse. Each lane holds "
            "bm*bn/(64*wm*wn) accumulators. f16_mmac steps 16 K values into FP32 vs 8 for f32_mmac. "
            "kmajor_prefetch and kmajor_double_buffer use 8-deep FP32 MMAC with packed FP16 LDS. "
            "Conventional tiles also allow "
            "16-deep f16_mmac. Prefetch costs VGPRs. Double buffering doubles LDS. "
            "The installed tile is still active after all rejections. Never restore it. "
            "For uneven_grid, try retiling the installed layout to raise minimum block count "
            "without losing throughput on the larger grid. More waves per block cannot fill idle CUs. "
            "For retile_with_b_order, K-major keeps the promoted B mapping; other layouts discard it."
            + direct
            + (" Fused bias and SiLU need two FP16 rounding points. Accumulation order matters."
               if task == "matmul_bias_silu_v1" else ""))
    rows = ("One wave per row avoids inter-wave barriers. More waves reduce work per lane on wide rows. "
            "Grid=ceil(M/rows_per_block). Preserve CU fill. A uint4 holds eight FP16 elements. "
            "Check measured resource fields before claiming spills. ")
    if task == "softmax_v1":
        return rows + (
            "half_regs caches the row. Its aligned vector path also retains exp values when "
            "ceil(N/(threads_per_row*vec_width))<=4. Watch spills. two_pass rereads scalar data "
            "for max, sum and output. Changing its vec_width alone has no effect.")
    return rows + (
        "For long signed rows prefer a residual-preserving mode on the first pass. Cancellation "
        "can invalidate an entire group even when only its widest rows fail. fp32 drops residuals. "
        "With multiple waves it "
        "broadcasts the result using two block barriers. The other modes use one barrier and let only "
        "lane zero write. Compare communication and active lanes, not just FLOPs. "
        "compensated_fp32 keeps residuals during accumulation and merging, at higher instruction cost. "
        "bounded_split_fp32 separates high and residual parts of bounded half inputs before independent "
        "FP32 reductions. Its aligned vec8 loop interleaves two independent streams and reduces only "
        "live wave partials. Rows above 8192 use compensation. When there are many rows, consider "
        "packing independent waves per block to amortize dispatch. Check active lanes and grid fill.")


def m2_recent(history, rid, group):
    """Use the same order as the visible geometry even after a split or JSON key sort."""
    rows = []
    keys = [d["shape"] for d in group["details"]]
    for r in history:
        if r.get("target") == rid:
            issue = stall_reason(r)
            if not issue and not r.get("promote") and r.get("reasons"):
                issue = r["reasons"][0].split(":")[-1]
            timing = r.get("timing", {})
            direct = [[timing[s].get("median"), r["statuses"][s]] if s in timing else None for s in keys]
            rows.append({"round": r["round"], "mechanism": r["mechanism"], "promoted": r["promote"],
                         "outcome": issue, "knobs": m2_knobs(r),
                         "max_iqr": max((d.get("max_iqr",0) for d in timing.values()), default=None),
                         "direct": direct if timing else []})
    return rows[-3:]


def m2_plan_payload(current, groups, history, stage, remaining):
    rows = []
    memory = proposal_memory(current, history, groups, m2=True)
    for i, rid in enumerate(m2_order(groups)):
        item = groups[rid]
        gap = sum(d["us"] * max(0, 1 - d["vs_torch"] / 1.5) for d in item["details"])
        rows.append({"i": i, "group": rid, "implementation": item["implementation"],
                     "contrast_layout": item.get("contrast"), "gap_us_to_1_5": round(gap, 3),
                     "choices": m2_choices(item), "events": item["events"], "pending": item["pending"],
                     "details": m2_geometry(item), "recent": m2_recent(history, rid, item),
                     "pmc": item.get("same_graph_initial_pmc", {}).get("metrics")})
        if item.get("unblocks"):
            rows[-1]["unblocks"] = item["unblocks"]
        if stage == 2 and current.task_key.startswith("matmul"):
            rows[-1]["installed"] = m2_installed(history, rid)
        if stage == 2 and item["weakest"] < 1.5 and "catalog/accum_mode=fp32" in item["mechanisms"]:
            launch = residual_launch(history, rid)
            if launch and not any(x["mechanism"] == "catalog/accum_mode=fp32"
                                  and wave_launch(x["knobs"]) == launch
                                  for x in memory["tried_knobs_by_target"][rid]):
                rows[-1]["accumulation_comparison"] = {
                    "launch": launch,
                    "hypothesis": "Residual arithmetic may limit throughput. Consider a direct fp32 comparison "
                                  "at this installed launch before varying more launch parameters. "
                                  "It must pass the same cancellation and accuracy tests."}
        if "masked_b_stride" in item["events"]:
            rows[-1]["source_opportunity"] = (
                "Unaligned leading dimension disables vector loads. Consecutive lanes of the current "
                "B loader walk K with row-major stride. Prefer a single GEMM_MASKED_B_ORDER slot "
                "experiment on memory coalescing before repeating tile tuning.")
    return {"task": current.task_key, "axes": list(current.abi.axes), "stage": stage, "remaining": remaining,
            "tradeoffs": m2_costs(current.task_key),
            "units": "vs_torch=PyTorch/HIP, us=median wall, direct=[parent/trial,raw verdict] in details order. "
                     "Logical rates are estimates.",
            "groups": rows, "same_run_promotions": m2_experience(history, None),
            "last_stall_reason": memory["last_stall_reason"],
            "tried_knobs_by_target": {rid: [v.get("knobs", v["fingerprint"]) for v in entries]
                                       for rid, entries in memory["tried_knobs_by_target"].items()}}


def m2_coder_payload(data, history, group):
    """A catalog decision needs the launch and knob domain. Only source edits need the code text."""
    rid = data["binding"]["regime"]
    task = data["binding"]["context"]["task_key"]
    data["tradeoffs"] = m2_costs(task)
    data["binding"] = {"regime": rid, "mechanism": data["binding"]["mechanism"],
                       "identity": digest(data["binding"])}
    data["contract"].pop("shapes", None)  # Geometry is already in the measured evidence.
    if "current_failure" in data:
        failure = dict(data["current_failure"])
        for row in group["details"]:
            failure["diagnostic"] = re.sub(r"\b" + re.escape(row["shape"]) + r"\b",
                                           str(row["dims"]), failure["diagnostic"])
        data["current_failure"] = failure
    if group["weakest"] < 1.5:
        data["same_run_hints"] = m2_experience(history, rid)
    data["earlier_same_group"] = m2_recent(history, rid, group)
    data["evidence"] = {"geometry": m2_geometry(group), "parent": group["implementation"],
                        "pmc": group.get("same_graph_initial_pmc", {}).get("metrics")}
    if data["earlier_same_group"]:
        data["evidence"]["direct"] = "[parent/trial, raw verdict] in geometry order."
    mechanism = data["binding"]["mechanism"]
    if mechanism == MASKED_B_SLOT or "knobs" in data:
        data["parent"].pop("source")
        if "current_failure" in data:
            data["current_failure"].pop("prior_source", None)
    if mechanism == MASKED_B_SLOT:
        data["contract"] = {
            "task": task, "slot": "Body only of [](unsigned linear, unsigned columns, unsigned pairs) -> uint2",
            "mapping": "Return make_uint2(column, k_pair). Cover each point of [0,columns) x [0,pairs) once. "
                       "Adjacent wave64 lanes receive consecutive linear indices in [0,columns*pairs).",
            "memory": "Each point reads two adjacent K rows at one column in row-major B[K,N] and writes "
                      "LDS[k_pair][column]. Derive a new index mapping to minimize memory transactions. "
                      "Use only integer arithmetic and these three arguments. Guards and all loads stay outside."
        }
    if "knobs" in data:
        family, choice = data["binding"]["mechanism"].split("/", 1)[1].split("=", 1)
        if family in data["knobs"]:
            data["knobs"][family] = [choice]
        if mechanism == "catalog/accum_mode=fp32":
            launch = residual_launch(history, rid)
            if launch and launch in data["knobs"].get("launch_tuple", ()):
                data["evidence"]["same_launch"] = launch
                data["evidence"]["contrast"] = "Isolate the cost of residual arithmetic with all other knobs fixed."
        if "bm" in data["knobs"]:
            data["tile_cost"] = m2_tiles(group, data["knobs"])
            data["evidence"]["installed"] = m2_installed(history, rid)
            data["intent"] = {k: v for k, v in data["intent"].items()
                              if k in ("stage", "hypothesis", "pending_gain", "events")}
            if group["implementation"].endswith("+slot:GEMM_MASKED_B_ORDER"):
                data["evidence"]["retile_with_b_order"] = "K-major retains the installed B mapping."
        data["contract"] = {"task": task,
                            "units": "vs_torch=PyTorch/HIP, us=full call",
                            "device": "gfx936, 80 CUs, 64 lanes/wave, 65536 B LDS"}
    return data


HW_PLAN = (
    "Hardware Judge. Rank each numbered group once (rank_i starts at 1). Choose route_i=tag/strategy|mechanism "
    "from the joint routes and idea_i=one numeric reason and change in <20 words. Coder sets free knobs. "
    "First cover weak, high-IQR controls and large wall gaps. Resolve unblocks and measured split/ conflicts. "
    "For refinement prefer a relevant slot_patch/ for local code, e.g. lane indexing or load scheduling. "
    "A slot route ends in |line from edit_sites. In idea_i name the expression and its concrete "
    "replacement or reordering. If you cannot state a different implementation, choose a catalog route. "
    "Reserve the single custom_hip_patch for a missing capability and name it. "
    "Check source_syntax: a width knob without wide types may do nothing. Aligned wide packets reduce load "
    "instructions. Caching avoids rereads but costs live state. Dependent work spanning waves pays for "
    "coordination; independent waves in a block do not share that cost. For long signed sums, preserve "
    "rounding residuals through merges. Bounded high/low decomposition can shorten dependency chains "
    "versus serial compensation when its range contract holds. Do not retry a "
    "failed numerical family blindly. Compare available grids with grid_blocks before requesting more blocks. "
    "One writer per output. No atomic accumulation, split-K, shape IDs, new kernels or exact-size routing. "
    "Avoid tried_knobs_by_target, inspect last_stall_reason. Only measured tests can promote."
)

HW_CODE = (
    " Test the selected physical idea across all shapes. Check actual proposed grids, not thread count. "
    "One wave per dependent result avoids cross-wave communication. Extra waves only help if they shorten "
    "long serial work with enough occupied lanes. Pack independent waves when many blocks remain; packing "
    "a short grid can starve CUs. Use wide aligned packets when supported with a safe tail. A flat contiguous "
    "stream can vectorize across row boundaries; a row-dependent mapping must check each row. Balance reuse "
    "against spills. More rows per block REDUCES grid. With many independent rows prefer packing waves "
    "while retaining CU reach. For 2D tiles balance reuse against masked edges and block count. "
    "Preserve rounding and signed cancellation accuracy. No atomic output or cross-block merge."
)


def hw_write_feedback(proposal):
    """Return a repairable ABI diagnostic before testing an unsupported partial-output merge."""
    from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings
    body = "\n".join(proposal.get(k, "") for k in ("kernel_body", "device_helpers", "replacement_code"))
    code = _strip_cpp_comments_and_strings(body)
    if re.search(r"\b(?:atomic\w+|__\w*atomic\w*)\s*\([^,;]*\boutput\b", code):
        raise ValueError("Output is uninitialized, use a single writer per result. "
                         "Combine contributions inside one block, then overwrite the result.")


def _hw_contract(current, *, helpers=False):
    from agent.hip_forge_bottleneck import HARDWARE
    from agent.hip_forge_generation import public_helpers
    from agent.hip_skeleton_agent import build_gen_coder_payload
    from optimization.hip_safe_baseline import SPEC
    from runner.task_registry import get_task_adapter

    raw = build_gen_coder_payload(task_key=current.task_key, required_symbol="forge_custom",
                                  abi=current.abi, shapes=())
    _, policy = get_task_adapter(current.task_key).load_contract("all", shape_spec=SPEC)
    contract = {k: raw[k] for k in ("required_signature", "axes", "args", "precision_rules")}
    contract["tolerance"] = {k: policy["tolerance"][k] for k in ("atol", "rtol")}
    contract.update(output_initialization="unspecified", partial_merge="unavailable")
    contract["device_limits"] = {k: HARDWARE[k] for k in (
        "arch", "compute_units", "wavefront_size", "max_threads_per_block",
        "lds_bytes_per_block", "lds_bytes_per_cu", "vgpr_max", "sgpr_max", "max_waves_per_cu")}
    if helpers:
        contract["helpers"] = public_helpers(raw["helpers"])
    return contract


def _hw_profile(group):
    """Compact evidence links for the model. The full raw values remain in the bound offer."""
    source = group["bottleneck_profile"]
    shapes = []
    for row in source["shapes"]:
        visible = {origin: {k: float(format(v, ".5g")) if isinstance(v, float) else v for k, v in fields.items()}
                   for origin, fields in row["metrics"].items()}
        links = [{"tag": item["tag"], "gap": item["gap"], "evidence": [e["field"] for e in item["evidence"]]}
                 for item in row["labels"]]
        shapes.append({"dims": row["dims"], **visible, "labels": links})
    return {"ranked_tags": source["ranked_tags"], "shapes": shapes}


def _decision_profile(group):
    """Send the relevant fields by origin. The offer retains the unabridged linked evidence."""
    p = _hw_profile(group)
    keep = {
        "measured": {"us", "vs_torch", "threads", "wall_iqr", "launch_floor_us", "kernel_time_us",
                     "l1_stall_pct", "lds_bank_conflict_pct", "l2_write_stall_pct"},
        "static_elf": {"vgpr_count", "sgpr_count", "group_segment_fixed_size", "vgpr_spill_count",
                       "sgpr_spill_count", "private_segment_fixed_size", "s_barrier_count"},
        "analytical_roofline": {"grid_blocks", "wall_gap_us", "grid_waves_per_cu", "limiting_resource",
                                 "waves_per_result_estimate", "terms_per_result", "results_per_block_mean",
                                 "aligned_vec_eligible", "cancellation_possible", "effective_bw_pct", "effective_compute_pct",
                                 "tail_waste_pct", "arithmetic_intensity", "ridge_flop_per_byte",
                                 "resource_relief_waves_per_cu", "l2_read_amplification"},
        "unknown": {"dram_bytes", "occupancy_pct", "dynamic_mmac_pct"},
    }
    for row, full in zip(p["shapes"], group["bottleneck_profile"]["shapes"], strict=True):
        for origin, fields in keep.items():
            row[origin] = {k: v for k, v in row[origin].items() if k in fields}
        present = set().union(*(row[t] for t in keep if t != "unknown"))
        for label in row["labels"]:
            label["evidence"] = [f for f in label["evidence"] if f in present]
        if full.get("signals"):
            row["signals"] = list(full["signals"])
    return p


def share_hw_fields(profiles):
    """Factor identical values under their original source, never across missing vs present."""
    rows = [r for p in profiles for r in p["shapes"]]
    common = {}
    for source in ("measured", "static_elf", "analytical_roofline", "unknown"):
        first = rows[0][source]
        shared = {k: v for k, v in first.items()
                  if all(k in r[source] and r[source][k] == v for r in rows[1:])}
        common[source] = shared
        for r in rows:
            for k in shared:
                del r[source][k]
    return common


def hw_tables(profiles):
    """Share repeated evidence links. Only pack fields with identical provenance and coverage."""
    common = share_hw_fields(profiles)
    rows = [r for p in profiles for r in p["shapes"]]
    columns, labels = {}, []
    for source in common:
        names = list(rows[0][source])
        if len(rows) >= 3 and names and all(r[source].keys() == rows[0][source].keys() for r in rows):
            columns[source] = names
            for r in rows:
                r[source] = [r[source][k] for k in names]
    for r in rows:
        links = []
        for item in r["labels"]:
            definition = {"tag": item["tag"], "evidence": item["evidence"]}
            if definition not in labels:
                labels.append(definition)
            links.append({"ref": labels.index(definition), "gap": item["gap"]})
        r["labels"] = links
    return {"common_metrics": common, "metric_columns": columns, "label_evidence": labels}


def _hw_recent(group, rid, history):
    from agent.hip_forge_bottleneck import ELF
    rows = []
    for item in [r for r in history if r.get("target") == rid][-3:]:
        direct = [[item.get("timing", {}).get(r["shape"], {}).get("median"),
                   item.get("statuses", {}).get(r["shape"])] for r in group["details"]]
        rows.append({"round": item["round"], "mechanism": item["mechanism"], "promoted": item["promote"],
                     "bottleneck": item.get("bottleneck"), "stall": stall_reason(item),
                     "blocked_by": item.get("blocked_by", []),
                     "rejections": sorted({r.split(":")[-1] for r in item.get("reasons", [])}),
                     "failed_stages": [a["stage"] for a in item.get("attempts", ()) if a.get("stage")],
                     "measured_parent_over_trial": direct if item.get("timing") else []})
        if item.get("numeric_failure"):
            rows[-1]["numeric_failure"] = item["numeric_failure"]
        if item.get("measured_launch"):
            rows[-1]["strategy"] = item.get("strategy")
            rows[-1]["measured_launch"] = [item["measured_launch"].get(d["shape"]) for d in group["details"]]
        changes, identical, launches = [], [], []
        idea = item.get("intent", "")
        for detail in group["details"]:
            change = item.get("isa_delta", {}).get(detail["shape"], {})
            if idea:
                idea = idea.replace(detail["shape"], str(detail["dims"]))
            identical.append(change.get("same_text"))
            launches.append(not change["same_launch"] if "same_launch" in change else None)
            before, after = change.get("static_before") or {}, change.get("static_after") or {}
            changes.append({k: [before[k], after[k]] for k in ELF
                            if k in before and k in after and before[k] != after[k]})
        if item.get("action") in ("slot_patch", "custom_hip_patch"):
            rows[-1]["prior_hypothesis"] = idea[:160]
            if any(v is not None for v in identical):
                rows[-1]["static_elf_identity_confirmed"] = identical
                rows[-1]["measured_launch_changed"] = launches
        if any(changes):
            rows[-1]["static_elf_changes"] = changes
    return rows


def hw_peer_feedback(history, target):
    """Compact measured comparisons from the same trajectory. Never carry executable text."""
    peers = {}
    for trial in reversed(history):
        group = trial.get("target")
        if not group or group == target or group in peers or not trial.get("promote") or not trial.get("graph_key"):
            continue
        gains = [v["median"] for k, v in trial.get("timing", {}).items()
                 if "median" in v and trial.get("statuses", {}).get(k) == "gain"]
        if not gains:
            continue
        attempted = trial.get("attempts") or [{}]
        knobs = attempted[-1].get("proposal", {}).get("knobs", {})
        peers[group] = {"group": group, "round": trial["round"], "mechanism": trial["mechanism"],
                        "tag": trial.get("bottleneck"), "knobs": knobs, "measured_min_gain": round(min(gains), 4)}
        if len(peers) == 3:
            break
    return list(peers.values())


def _hw_common(current, groups, history, *, helpers=False):
    from agent.hip_forge_bottleneck import action_menu
    tags = dict.fromkeys(t for g in groups.values() for t in g["bottleneck_profile"]["ranked_tags"])
    contract = _hw_contract(current, helpers=helpers)
    if not helpers:
        contract.pop("args")
        contract.pop("required_signature")
    data = {**proposal_memory(current, history, groups, m2=True), "actions": action_menu(tags),
            "contract": contract,
            "units": "us=full call, vs_torch=Torch/HIP, target 1.5. Common fields plus metric_columns by "
                     "source. ref indexes label_evidence. Grids and packets are analytical. "
                     "Syntax is lexical, including conditional paths. No dynamic occupancy inferred."}
    failures = [r["numeric_failure"] for r in history if r.get("numeric_failure")]
    if failures:
        data["recent_numeric_failures"] = failures[-2:]
    return data


def _excerpt(source, size):
    if len(source) <= size:
        return source
    return source[:size//2] + "\n/* excerpt */\n" + source[-size//2:]


def _recent_summary(group, rid, history):
    records = _hw_recent(group, rid, history)
    return [{k: v for k, v in r.items() if v not in (None, [], {})} for r in records[-2:]]


def _slot_text(source, name):
    from agent.hip_forge_local import PREFIX, loop_slots
    from optimization.hip_gfx936_library import extract_slots
    entry = (loop_slots(source) if name.startswith(PREFIX) else extract_slots(source)).get(name)
    return entry["body"] if entry else None


def hw_plan_payload(current, groups, history, stage, remaining, *, preview=None):
    from agent.hip_forge_actions import proposal_schema
    from agent.hip_forge_bottleneck import source_traits
    data = _hw_common(current, groups, history)
    domains = {}
    for m in sorted({m for g in groups.values() for m in g["mechanisms"] if m.startswith("catalog/")}):
        for name, field in proposal_schema(current.task_key, m, "plan")["properties"].items():
            if "enum" in field and name not in ("ticket", "action"):
                domains.setdefault(name, set()).update(field["enum"])
    data["catalog_knobs"] = {name: sorted(values) for name, values in domains.items()}
    rows, sources, syntax = [], {}, {}
    for i, rid in enumerate(sorted(groups)):
        g = groups[rid]
        parent = variant_for(current, rid)
        ref = parent.source_sha256[:16]
        sources[ref] = {"source": _excerpt(parent.hip_source, 480), "source_syntax": source_traits(parent.hip_source)}
        row = {"i": i, "group": rid, "choices": g["mechanisms"], "events": g["events"],
               "source_ref": ref, "bottleneck_profile": _decision_profile(g)}
        attempts = [r for r in history if r.get("source_group")==parent.source_sha256
                    and r.get("action")=="slot_patch" and
                    set(r.get("reasons",())) & {"duplicate_device_code","gate0_unchanged_slot"}]
        if attempts:
            row["ineffective_edits_on_same_source"] = [
                [r["mechanism"], r.get("strategy"),r["reasons"][0]] for r in attempts[-2:]]
        costs = [(d["vs_torch"],d["us"]*(1-d["vs_torch"])) for d in g["details"]
                 if d.get("vs_torch") is not None and d.get("us") is not None]
        if costs:
            row["measured_gap"] = dict(min_speedup=min(c[0] for c in costs),
                                       largest_excess_us=max(0,max(c[1] for c in costs)))
        if g.get("routes"):
            row["routes"] = g["routes"]
        if g.get("edit_sites"):
            row["edit_sites"] = g["edit_sites"]
        if g["unblocks"]:
            row["unblocks"] = g["unblocks"]
        if g["pending"]:
            row["pending_gain"] = g["pending"]
        if "retry_whole_group" in g["events"]:
            row["retry"] = ("Split failed to preserve the inherited branch. Pick a fresh whole-group "
                            "configuration to stabilize the slower members while keeping the observed gains.")
        if recent := _recent_summary(g, rid, history):
            row["recent"] = recent
        if preview:
            ranges, traits = preview(rid, g["mechanisms"], data["tried_knobs_by_target"][rid])
            if ranges:
                row["analytical_roofline"] = {"untried_grid_blocks_min_max": ranges}
            for family, types in traits.items():
                syntax.setdefault(family, set()).update(types)
        for m in g["mechanisms"]:
            if m.startswith("slot_patch/") and m not in g.get("edit_sites", {}):
                body = _slot_text(parent.hip_source, m.split("/",1)[1])
                if body:
                    row.setdefault("fixed_launch_edits", {})[m] = _excerpt(body.strip(), 240)
        rows.append(row)
    if syntax:
        data["source_syntax"] = {"possible_wide_types_by_family": {k:sorted(v) for k,v in syntax.items()}}
    data.update(stage=stage, remaining=remaining, groups=rows, sources=sources, peers=hw_peer_feedback(history, None),
                **hw_tables([r["bottleneck_profile"] for r in rows]))
    return data


def _packet_options(group, options, knobs):
    """Factor the per-lane model across identical thread/width pairs, retaining all joint choices."""
    from agent.hip_forge_bottleneck import packet_cost
    costs = {}
    shapes = [s["metrics"]["analytical_roofline"] for s in group["bottleneck_profile"]["shapes"]]
    if not all(s.get("terms_per_result") for s in shapes):
        return {}
    for key in options["launch_tuple"]:
        args = {k:v[0] for k,v in knobs.items() if len(v)==1}
        args.update(zip(options["launch_order"], map(int, key.split("/")), strict=True))
        if "threads_per_row" not in args or "vec_width" not in args:
            return {}
        threads, width = args["threads_per_row"], args["vec_width"]
        if width > 1 and not options["source_syntax"][key]["wide_types"]:
            continue
        ref = f"{threads}/{width}"
        if ref not in costs:
            per = [packet_cost(s, threads_per_row=threads, vec_width=width) for s in shapes]
            costs[ref] = [per[0]["waves_per_result"], min((x["packet_lane_fill_pct"] for x in per
                                                         if x["packet_lane_fill_pct"] is not None), default=None),
                          max(x["packet_iterations"] for x in per), max(x["tail_elements"] for x in per)]
    return {"packet_columns":["waves_per_result","min_full_packet_lane_fill_pct","max_packet_iterations",
                              "max_tail_elements"],"packet_by_threads_width":costs}


def hw_coder_payload(current, locked, group, decision, history, spec, failure=None, *, options=None):
    from agent.hip_forge_bottleneck import source_traits, tile_costs
    from agent.hip_forge_local import PREFIX
    rid, mechanism = locked["regime"], locked["mechanism"]
    parent = variant_for(current, rid)
    catalog = mechanism.startswith("catalog/")
    data = _hw_common(current, {rid: group}, history, helpers=mechanism.startswith("custom_hip_patch"))
    tag, strategy = decision["bottleneck"], decision["strategy"]
    if tag in data["actions"] and strategy in data["actions"][tag]:
        data["actions"] = {tag: {strategy:data["actions"][tag][strategy]}}
    data.update(binding={"regime":rid, "mechanism":mechanism, "identity":digest(locked)[:16]},
                intent={k: decision[k] for k in ("bottleneck", "strategy", "hypothesis", "events", "stage")},
                bottleneck_profile=_decision_profile(group), recent=_recent_summary(group, rid, history),
                peers=hw_peer_feedback(history, rid),
                parent={"source":parent.hip_source, "launch":parent.launch_spec.to_dict()})
    data.update(hw_tables([data["bottleneck_profile"]]))
    if catalog:
        if options is not None:
            data["parent"] = {"source":_excerpt(parent.hip_source, 320),
                              "source_syntax":source_traits(parent.hip_source)}
        data["knobs"] = {k: v["enum"] for k, v in spec["properties"].items()
                         if "enum" in v and k not in ("ticket", "action", "launch_tuple")}
        if options:
            data["launch_order"] = options["launch_order"]
            if options.get("constraints"):
                data["factory_constraints"] = options["constraints"]
            data["format"] = "Pick one slash-separated launch_tuple from by_tuple in launch_order. Family fixed."
            data["source_syntax"] = {"wide_types":sorted({t for x in options["source_syntax"].values()
                                                         for t in x["wide_types"]})}
            data["analytical_roofline"] = {**options["analytical_roofline"],
                                           **_packet_options(group, options, data["knobs"]),
                                           "grid_blocks_before": [math.prod(r["grid"]) for r in group["details"]]}
        else:
            outputs = [s["metrics"]["analytical_roofline"].get("output_shape")
                       for s in group["bottleneck_profile"]["shapes"]]
            if tiles := tile_costs(outputs, data["knobs"]):
                data["analytical_roofline"] = tiles
    elif mechanism.startswith("slot_patch/"):
        slot = mechanism.split("/", 1)[1]
        from agent.hip_forge_local import edit_contract, edit_context
        data["only_editable_body"] = _slot_text(parent.hip_source, slot)
        data["edit_contract"] = edit_contract(data["only_editable_body"] or "")
        if "edit_anchor" in decision:
            data["intent"]["edit_anchor"] = decision["edit_anchor"]
            data["parent"]["source"] = edit_context(parent.hip_source, data["only_editable_body"])
            data["edit_contract"] += " Return the entire edited body. Identical tokens end the turn."
        if slot.startswith(PREFIX):
            data["scope"] = ("Only replace straight-line statements INSIDE the indicated loop. Header, "
                             "index, guards and braces stay fixed. No control flow, barriers or shuffles.")
    if failure:
        diagnostic = failure["diagnostic"]
        for rows in group_shapes(current).values():
            for row in rows:
                diagnostic = diagnostic.replace(row["shape_id"], str(row["values"]))
        data["current_failure"] = {"diagnostic": diagnostic,
                                   **{k: failure[k] for k in ("stage", "response", "previous_round") if k in failure}}
    return data


def proposal_identity(locked, actual):
    """Use decoded knobs, exact body and launch, or a replacement on its actual slot parent."""
    scope = {"task": locked["context"]["task_key"], "target": locked["regime"],
             "version": locked["regime_version"], "mechanism": locked["mechanism"]}
    if actual["action"] == "slot_patch" or locked["mechanism"] == "custom_hip_patch/launch_body":
        scope["slot_parent"] = locked["source"]
    item = {"fingerprint": digest([scope, actual]), "version": scope["version"]}
    if actual["action"] == "instantiate_skeleton":
        item["knobs"] = {k: v for k, v in actual.items() if k != "action"}
    if "slot_parent" in scope:
        item["slot_parent"] = scope["slot_parent"]
    return item


def proposal_version(rows, splits, *, m2=False):
    # The full route stays locked in binding(). An unrelated split does not
    # change the device work of a catalog proposal on these same rows.
    return digest({"rows": rows}) if m2 else digest({"rows": rows, "splits": splits})


def proposal_memory(current, history, targets, *, m2=False):
    """One arm only. Record the first charged attempt, never expose historical kernel text."""
    rows = group_shapes(current)
    tried, last = {}, {}
    for rid in targets:
        version = proposal_version(rows[rid], current.custom_splits, m2=m2)
        entries = {}
        last[rid] = None
        for r in history:
            if r.get("target") != rid:
                continue
            last[rid] = stall_reason(r)
            for i, attempt in enumerate(r.get("attempts", [])):
                item = attempt.get("proposal")
                if not item or item["version"] != version:
                    continue
                if "slot_parent" in item and item["slot_parent"] != variant_for(current, rid).source_sha256:
                    continue
                key = item["fingerprint"]
                entries.setdefault(key, {"round": r["round"], "attempt": i, "mechanism": r["mechanism"],
                                         **{k: item[k] for k in ("fingerprint", "knobs") if k in item}})
        tried[rid] = list(entries.values())
    return {"tried_knobs_by_target": tried, "last_stall_reason": last}


def duplicate_rejection(locked, reply, proposal, tried):
    prior = next((r for r in tried if r["fingerprint"] == proposal["fingerprint"]), None)
    if prior is None:
        return None
    return {"stage": "precheck_duplicate_knobs", "binding": digest(locked), "response": reply,
            "previous_round": prior["round"], "previous_attempt": prior["attempt"],
            "fingerprint": prior["fingerprint"],
            "diagnostic": "Already submitted for this group. Choose an untried implementation "
                          "within the locked mechanism. Another duplicate ends this turn."}


def judge_payload(context, current, receipt, selection, history):
    option_groups = {}
    for rid, group in selection["groups"].items():
        previous = [e for e in history if e.get("target") == rid][-3:]
        recent = [prior_summary(e) for e in previous]
        option_groups[rid] = {**group, "prior_attempts": recent}
    attention = []
    for name, group in option_groups.items():
        details = group["details"]
        excess = sum(max(0, d["us"] * (1.0 - d["vs_torch"])) for d in details)
        attention.append({"group": name, "slow_shapes": sum(d["vs_torch"] < 1 for d in details),
                          "excess_us": round(excess, 4), "worst": round(group["weakest"], 4),
                          "attempts": group["visits"], "split_evidence": bool(group.get("split_options"))})
    attention.sort(key=lambda r: (not bool(r["slow_shapes"]), bool(r["attempts"]),
                                  not r["split_evidence"], -r["excess_us"], r["worst"]))
    return {**proposal_memory(current, history, option_groups),
            "attention": attention, "context": context, "round": len(history) + 1, "remaining": selection["remaining"],
            "portfolio": receipt["candidate_id"], "route": selection["route"],
            "contract": {"axes": list(current.abi.axes), "precision": list(current.abi.precision_rules)},
            "device": {"arch": "gfx936", "wave": 64, "CUs": 80, "LDS_bytes": 65536},
            "groups": option_groups, "budget": selection["budget"],
            "units": "us=full call median; vs_torch=PyTorch time / HIP time; "
                     "logical_GB_s=minimum tensor bytes / us / 1000; prior attempts carry original parents."}


def prior_summary(entry):
    """Surface the failed legal choices, without transferring code or the old hypothesis."""
    fields = ("round", "mechanism", "statuses", "timing", "knobs", "reasons", "promote",
              "isa_delta", "parent_id", "graph_key")
    info = {k: entry[k] for k in fields if k in entry}
    failures = [{k: log[k] for k in ("stage", "knobs") if k in log}
                for log in entry.get("attempts", []) if "stage" in log]
    if failures:
        info["rejected_configurations"] = failures
    return info


def target_of(choice):
    parts = choice.split("::")
    require(len(parts) == 2 and all(parts), "invalid decision")
    return parts


def assert_target(requested, selected):
    require(requested == selected, "stale target: cannot pair a redirected group with the prior hypothesis")


def binding(context, current, receipt, offer, decision, *, turn, target=None):
    rid, mechanism = target_of(decision["choice"])
    assert_target(rid, rid if target is None else target)
    require(decision["choice"] in choices(offer["groups"]) and decision["hypothesis"].strip()
            and decision["falsifier"].strip(), "inactive target or missing hypothesis")
    require(context["task_key"] == current.task_key and context["task_hash"] == current.task_hash
            and context["pci"] == receipt["pci"] and offer["route"] == digest(current.to_summary_dict()),
            "stale contract or route")
    rows = group_shapes(current)[rid]
    group = offer["groups"][rid]
    var = variant_for(current, rid)
    require(group["evidence"] == digest({"parent": receipt["candidate_id"], "source": var.source_sha256,
            "report": receipt["report_sha256"], "group": rid, "details": group["details"]}),
            "foreign evidence")
    return {"context": context, "round": turn, "regime": rid, "mechanism": mechanism,
            "regime_version": proposal_version(rows, current.custom_splits,
                                              m2=context.get("arm") == "M2" or context.get("planner") == "hw_bottleneck"),
            "parent_bundle": receipt["candidate_id"], "source": var.source_sha256,
            "route": offer["route"], "report": receipt["report_sha256"],
            "input": receipt["input_hash"], "environment": receipt["environment_id"],
            "hypothesis": digest(decision), "evidence": group["evidence"],
            "budget": digest(offer["budget"]), "offer": digest(offer)}


def verify_binding(locked, **kwargs):
    require(digest(binding(**kwargs)) == digest(locked), "stale handoff")
    return digest(locked)


def repair_binding(locked, failure, count):
    require(1 <= count <= 2 and (failure["stage"].startswith(("gate0", "gate1", "gate2"))
            or failure["stage"] == "precheck_duplicate_knobs")
            and failure["binding"] == digest(locked) and failure["response"] and failure["diagnostic"],
            "unauthorized repair")
    return digest({"round_binding": locked, "failure": failure, "repair_count": count})


def replay_redirects(base, tasks):
    """Read archived developer-set decisions only. Never pass this evidence to a new campaign."""
    from scripts.hip_v7_qwen_baseline import prior_folders
    rejected = []
    for task, directory in prior_folders(base / "results/formal_runs/qwen38_prior", tasks).items():
        for step in read(directory / "trajectory.json")["rounds"]:
            if not step.get("cooldown_redirect"):
                continue
            request = directory / f"round-{step['round']}/coder/request.json"
            payload = json.loads(read(request)["messages"][-1]["content"])
            judge = step["judge"]
            require(payload["task_key"] == task and payload["hypothesis"] == judge["hypothesis"]
                    and payload["regime_id"] == step["regime_id"], "unexpected archived redirect")
            try:
                assert_target(judge["target_regime_id"], payload["regime_id"])
            except ValueError:
                rejected.append({"task": task, "round": step["round"], "request_hash": sha(request)})
    require(len(rejected) == 11, "archived handoff regression")
    return rejected
