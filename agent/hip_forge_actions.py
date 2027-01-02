"""One menu controls Judge visibility, Coder/Debugger schemas and actual HIP materialization."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import json
import re

from agent.hip_forge_generation import _fragment, _RULES, materialize, numerical_contract, public_helpers, schema_for
from agent.hip_forge_roles import STRING, enum, m2_row_costs, proposal_memory, schema, validate, wave_launch
from agent.hip_forge_runtime import require
from agent.hip_skeleton_agent import build_gen_coder_payload, materialize_candidate_variant
from optimization.hip_geometry_routing import group_shapes, variant_for
from optimization.hip_gfx936_library import apply_slot_patch, describe_skeleton_for_task, extract_slots
from optimization.hip_safe_baseline import SPEC


def catalog(task, *, m2=False):
    # No defaults, hardware notes, examples or task-specific winners.
    from optimization.hip_gfx936_library import SKELETON_CATALOG
    if task not in SKELETON_CATALOG:
        return {}
    knobs = dict(describe_skeleton_for_task(task)["allowed_knobs"])
    if "pipeline" in knobs:
        knobs["pipeline"] = [*knobs["pipeline"], "kmajor_prefetch", "kmajor_double_buffer"]
        if m2 and task == "matmul_v1":
            knobs["pipeline"].extend(["kmajor_f16_prefetch", "kmajor_f16_double_buffer"])
    if task == "reduce_sum_v1":
        # The old kahan_f32 factory reduces lanes in f64. This contract requires FP32.
        knobs["accum_mode"] = ["fp32", "compensated_fp32"]
        if m2:
            knobs["accum_mode"].append("bounded_split_fp32")
    return knobs


def knobs_for(task, mechanism):
    menu = catalog(task, m2=(mechanism == "catalog/accum_mode=bounded_split_fp32"
                             or mechanism.startswith("catalog/pipeline=kmajor_f16_")))
    if mechanism.startswith("catalog/pipeline=kmajor_"):
        require("pipeline" in menu, "K-major requires GEMM")
        menu = {k: domain for k, domain in menu.items() if k not in ("precision", "pad_a", "pad_b", "b_layout")}
        menu["kk_dbuf"] = [0, 1]
    return menu


def knob_family(task):
    menu = catalog(task)
    return next((k for k in ("pipeline", "cache_mode", "accum_mode", "vec_width") if k in menu), None)


JOINT = "custom_hip_patch/launch_body"


def joint_helpers(parent):
    """Return only trusted helper definitions from a single-entry scaffold."""
    if not parent.primitive_id.startswith(("generated_c0_body_scaffold", "custom_hip_patch", "safe_baseline:")):
        return None
    parts = re.split(r'extern\s+"C"\s+__global__\s+void\s+', parent.hip_source)
    if len(parts) != 2:
        return None
    try:
        return _fragment(parts[0], helpers=True)
    except ValueError:
        return None


def actions(portfolio, arm, *, slots=True, splits=None, hardware=False):
    require(arm in ("M", "M2", "K", "F", "S"), "unsupported arm")
    task = portfolio.task_key
    family = knob_family(task)
    available = {}
    for rid in group_shapes(portfolio):
        menu = [f"catalog/{family}={value}" for value in catalog(task, m2=hardware or arm == "M2").get(family, ())]
        if arm != "K":
            menu += ["custom_hip_patch"]
            parent = variant_for(portfolio, rid)
            if hardware and arm != "M2" and joint_helpers(parent) is not None:
                menu.append(JOINT)
            if slots and parent.primitive_id not in ("custom_hip_patch",) and not rid.startswith("__"):
                menu.extend("slot_patch/" + k for k, v in extract_slots(parent.hip_source).items()
                            if v["tier"] == "core")
        if splits:
            menu.extend("split/" + k for k in splits.get(rid, {}))
        available[rid] = menu
    return available


def action_of(mechanism):
    return "instantiate_skeleton" if mechanism.startswith("catalog/") else mechanism.split("/")[0]


def proposal_schema(task, mechanism, tag):
    action = action_of(mechanism)
    fields = {"ticket": enum([tag]), "action": enum([action])}
    if action == "instantiate_skeleton":
        for k, options in knobs_for(task, mechanism).items():
            domain = [x for x in options if k != knob_family(task) or mechanism == f"catalog/{k}={x}"]
            require(domain, "unlisted mechanism")
            fields[k] = {"type": "integer" if type(options[0]) is int else "string", "enum": domain}
    elif action == "slot_patch":
        fields.update(slot_id=enum([mechanism.split("/", 1)[1]]), replacement_code=STRING)
    elif action == "custom_hip_patch":
        fields.update({k: v for k, v in schema_for("body")["properties"].items() if k != "hypothesis"})
        if mechanism == JOINT:
            del fields["device_helpers"]
    else:
        raise ValueError("route-only choices do not request code")
    fields.update(steps=STRING, risk=STRING)
    return schema(fields)


def implementation(reply):
    """Within a bound choice only. Changing a ticket or an explanation is not a repair."""
    return {k: v for k, v in reply.items() if k not in ("ticket", "steps", "risk")}


def proposal_request(task, mechanism, tag, rejected, *, tried=(), wave_rows=False):
    """Compact row/element domains have an exact correlated grammar for repairs.

    The family stays fixed by Judge. Include every remaining legal tuple, without
    performance ranking. Larger GEMM domains retain independent fields.
    """
    spec = proposal_schema(task, mechanism, tag)
    rejected = [*rejected, *(r["knobs"] for r in tried if r["mechanism"] == mechanism and "knobs" in r)]
    wave_rows = wave_rows and task == "reduce_sum_v1"
    if (not rejected and not wave_rows) or action_of(mechanism) != "instantiate_skeleton":
        return spec, {}
    keys = knobs_for(task, mechanism)
    if "wm" in keys:
        return spec, {}
    family = knob_family(task)
    fields = [k for k in keys if k != family]
    compared = fields
    if tried and task == "softmax_v1" and mechanism == "catalog/cache_mode=two_pass":
        # This factory emits three scalar loops regardless of vec_width.
        compared = [k for k in fields if k != "vec_width"]
    allowed = []
    for values in product(*(keys[k] for k in fields)):
        params = dict(zip(fields, values))
        if params.get("rows_per_block", 1) > 1 and params["threads_per_row"] != 64:
            continue
        if any(all(r[k] == params[k] for k in compared) for r in rejected):
            continue
        if wave_rows:
            allowed.append(wave_launch(params))
        else:
            allowed.append("/".join(map(str, values)))
    if not allowed:
        return spec, {}  # The regular precheck still handles a depleted domain.
    props = {k: v for k, v in spec["properties"].items() if k not in fields + ["steps", "risk"]}
    props.update(launch_tuple=enum(allowed), steps=STRING, risk=STRING)
    order = ["waves_per_row", "rows_per_block", "vec_width"] if wave_rows else fields
    return schema(props), {"launch_order": order, "launch_tuple": allowed}


def decode_proposal(reply, options):
    """Decode the one tuple the model explicitly selected. Never infer missing knobs."""
    if not options:
        return dict(reply)
    output = dict(reply)
    values = output.pop("launch_tuple")
    require(values in options["launch_tuple"], "unoffered launch tuple")
    names = options["launch_order"]
    words = values.split("/")
    require(len(words) == len(names) and not (set(names) & output.keys()), "ambiguous launch tuple")
    if names[0] == "waves_per_row":
        waves, rows, width = (int(x[:-1]) for x in words)
        output.update(threads_per_row=64 * waves, rows_per_block=rows, vec_width=width)
    else:
        output.update(zip(names, map(int, words)))
    return output


def proposal_prompt(action, repair=False, single=False):
    role = "one autonomous engineer" if single else ("Debugger" if repair else "Coder")
    instruction = (
        f"You are {role}. Follow the locked target, mechanism and current parent. "
        "Never resubmit a tried_knobs_by_target entry. Check last_stall_reason. Changing only the "
        "explanation is not a new proposal. For source edits change the executable implementation. "
        "Preserve the mathematical and precision contract. No test-specific behavior, hidden data, "
        "shape IDs, exact geometry matching, external memory or new kernels. "
        "Keep steps under 30 words and risk under 15 words. No analysis in these fields. JSON only. "
    )
    if repair:
        instruction += ("Fix only the stated failure. Preserve the algorithm and goal. A repeated failed "
                        "implementation ends this turn. Change executable logic or launch fields. ")
    if action == "instantiate_skeleton":
        return instruction + ("Choose an explicit value for every catalog knob. Reason about lane utilization, "
                              "blocks per CU, register pressure and boundary work. Do not repeat a failed graph. ")
    if action == "slot_patch":
        return instruction + ("Emit just the complete replacement for the named core SLOT. Preserve its local "
                              "variable contract, launch, barriers, guards, outer braces and pointer types. "
                              "Do NOT copy any @SLOT markers, enclosing branches, tail or adjacent statements.")
    return instruction + ("Write complete new device_helpers (empty if not needed) and kernel_body. "
                          "kernel_body starts with the first local C++ statement and ends with the last. "
                          "No extern C, no __global__, no function header, no enclosing braces. "
                          "required_signature is a read-only description of pointers in scope. No directives "
                          "except #pragma unroll. Supply all launch fields, integer expressions using "
                          "HIP_DIM_* or HIP_NUMEL, ceildiv, //, 1 on unused axes and 0 dynamic bytes "
                          "if none. Do not use FP64. ") + _RULES.replace(
                              "Start with a simple, complete reference implementation. ", "")


def constraints(task, mechanism=""):
    keys = knobs_for(task, mechanism)
    if "kk_dbuf" in keys:
        direct = "=kmajor_f16_" in mechanism
        operand = ("K-major four-half fragments, MMAC K step 16, FP32 accumulation"
                   if direct else "K-major pairs in FP16 LDS promoted to FP32 MMAC")
        double = "kmajor_f16_double_buffer" if direct else "kmajor_double_buffer"
        return [operand + ", no split-K or padding.",
                "bm divisible by 16*wm and bn by 16*wn. threads = 64*wm*wn <= 1024.",
                "bm*bk <= 32*threads and bn*bk <= 64*threads. kk_dbuf=1 overlaps two K fragments.",
                f"LDS = 2*bk*(bm+bn) bytes doubled for {double}, limit 65536."]
    if "wm" in keys:
        return [
            "bm divisible by 16*wm; bn divisible by 16*wn; block=64*wm*wn <= 1024.",
            "FP16 LDS (f16_mmac or f32_mmac_lds_f16): pad_a divisible by 4; "
            "transposed_vec4 requires pad_b multiple 4, row_major requires pad_b multiple 8.",
            "FP32 LDS (f32_mmac): only transposed_vec2 or row_major, both pads even.",
            "LDS bytes = element_size * (bm*(bk+pad_a) + (transposed ? bn*(bk+pad_b) : "
            "bk*(bn+pad_b))) * (double_buffer ? 2 : 1) <= 65536.",
        ]
    if "rows_per_block" in keys:
        return ["rows_per_block>1 requires threads_per_row=64. Product <=1024.",
                "vec_width counts FP16 elements. A cached row may increase register pressure."]
    return ["Use aligned vector main loop and preserve the scalar tail. "
            "Items per thread multiply vector width and reduce the number of blocks."]


def code_payload(current, locked, group, decision, recent, *, failure=None, options=None, history=()):
    rid = locked["regime"]
    parent = variant_for(current, rid)
    action = action_of(locked["mechanism"])
    task = current.task_key
    abi = current.abi
    contract = build_gen_coder_payload(task_key=task, required_symbol="forge_custom",
                                       abi=abi, shapes=group_shapes(current)[rid])
    contract["helpers"] = public_helpers(contract["helpers"], task)
    numerics = numerical_contract(abi, SPEC)
    if "layout" in numerics:
        numerics["layout"] = ("Row-major A[M,K], B[K,N], output[M,N]. All threads must participate in "
                              "cooperative tile loads and barriers. Guard loads and stores separately.")
    if action == "instantiate_skeleton":
        contract.pop("helpers")
    data = {**proposal_memory(current, history, [rid], m2=locked["context"].get("arm") == "M2"),
            "binding": locked, "intent": decision, "contract": contract, "numerics": numerics,
            "parent": {"source": parent.hip_source, "launch": parent.launch_spec.to_dict()},
            "evidence": group, "earlier_same_group": recent[-2:]}
    if action == "instantiate_skeleton":
        data.update(knobs=knobs_for(task, locked["mechanism"]), legality=constraints(task, locked["mechanism"]))
        if options and options["launch_order"][0] == "waves_per_row":
            data["row_cost"] = m2_row_costs(group, data["knobs"])
            data["knobs"] = {**options, "locked_family": locked["mechanism"],
                             "instruction": "w = waves per row, r = independent rows per block, "
                                            "h = FP16 elements per load. Pick one listed tuple. "
                                            "Each wave has 64 lanes. Only 1w avoids cross-wave reduction. "
                                            "For high grid counts, use r to pack waves without a barrier."}
        elif options:
            data["knobs"] = {**options, "locked_family": locked["mechanism"],
                             "instruction": "Select one listed slash-separated tuple in launch_order. "
                                            "Earlier failed tuples have been removed."}
    if action == "slot_patch":
        slot = locked["mechanism"].split("/", 1)[1]
        original = extract_slots(parent.hip_source)[slot]["body"]
        data["only_editable_body"] = original
        data["parent"]["source"] = parent.hip_source.replace(original, "/* ONLY EDITABLE BODY */\n", 1)
    if failure:
        data["current_failure"] = failure
    return data


def kmajor(task, rid, locked, attempt, knobs, *, masked_slots=False):
    from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip
    from optimization.hip_multishape import HIPRegimeVariant
    params = dict(knobs)
    pipeline = knobs["pipeline"]
    if pipeline.startswith("kmajor_f16_"):
        params["precision"] = "f16_mmac"
        pipeline = pipeline.replace("kmajor_f16_", "kmajor_", 1)
    params["pipeline"] = {"kmajor_prefetch": "reg_prefetch", "kmajor_double_buffer": "reg_double_buffer"}[pipeline]
    params["kk_dbuf"] = bool(knobs["kk_dbuf"])
    params["fused_epilogue"] = "plain" if task == "matmul_v1" else "bias_silu_dual_round"
    generated = make_mmac_gemm_kmaj_hip(symbol=f"km_r{locked['round']}_a{attempt}", split_k=1,
                                       masked_slots=masked_slots, **params)
    variant = HIPRegimeVariant(rid, generated.hip_source, generated.launch_spec, generated.primitive_id,
                               locked["parent_bundle"], locked["round"])
    require(not variant.launch_spec.workspace and not variant.launch_spec.extra_calls, "single kernel only")
    return variant, {**generated.knobs, "menu_pipeline": knobs["pipeline"]}


def materialize_action(current, locked, reply, *, tag, arm, attempt, slots=True):
    rid, mechanism = locked["regime"], locked["mechanism"]
    task = current.task_key
    context = locked.get("context", {})
    hardware = context.get("planner") == "hw_bottleneck"
    require(context.get("arm", arm) == arm and
            mechanism in actions(current, arm, slots=slots, hardware=hardware)[rid], "arm or slot denied")
    validate(reply, proposal_schema(task, mechanism, tag))
    parent = variant_for(current, rid)
    require(parent.source_sha256 == locked["source"], "stale action parent")
    action = reply["action"]
    if action == "custom_hip_patch":
        if mechanism == JOINT:
            reply = dict(reply, device_helpers=joint_helpers(parent))
        variant = materialize(current.abi, reply, "body", "forge_custom")
        require(not re.search(r"\b(?:double|hlk_\w*_f64)\b|@(?:END_)?SLOT:", variant.hip_source),
                "unauthorized precision or slot marker")
        variant = replace(variant, regime_id=rid, primitive_id=action, round_index=locked["round"],
                          parent_regime_source=locked["parent_bundle"])
        return variant, {}
    if action == "slot_patch":
        _fragment(reply["replacement_code"])
        require(not re.search(r"\b(?:double|hlk_\w*_f64)\b", reply["replacement_code"]), "FP64 patch")
        response = reply
    else:
        knobs = {k: reply[k] for k in knobs_for(task, mechanism)}
        if "kk_dbuf" in knobs:
            # If a leading dimension breaks vector alignment every K tile takes the masked loop.
            masked = (hardware or arm == "M2") and slots and any(n % 8 or k % 8 for _, n, k in
                                                   (r["values"] for r in group_shapes(current)[rid]))
            candidate, facts = kmajor(task, rid, locked, attempt, knobs, masked_slots=masked)
            # A retile from the live parent keeps its measured indexing change. No other
            # group, rejected proposal or trajectory is consulted. The trial is fully rechecked.
            slot = "GEMM_MASKED_B_ORDER"
            if masked and arm != "K" and parent.primitive_id.endswith("+slot:" + slot):
                mapping = extract_slots(parent.hip_source)[slot]["body"]
                candidate = replace(candidate, hip_source=apply_slot_patch(candidate.hip_source, slot, mapping),
                                    primitive_id=candidate.primitive_id + "+slot:" + slot)
                facts["inherited_slot"] = slot
            return candidate, facts
        if task == "reduce_sum_v1" and knobs["accum_mode"] in ("compensated_fp32", "bounded_split_fp32"):
            from optimization.hip_forge_reduction import wave_sum
            return wave_sum(rid=rid, turn=locked["round"], attempt=attempt,
                            parent=locked["parent_bundle"], knobs=knobs), knobs
        response = {"action": action, "knobs_json": json.dumps(knobs)}
    candidate, knobs, _ = materialize_candidate_variant(
        task_key=task, regime_id=rid, round_idx=locked["round"], attempt_tag=f"a{attempt}",
        response=response, parent_bundle_id=locked["parent_bundle"], parent_variant=parent)
    return candidate, knobs
