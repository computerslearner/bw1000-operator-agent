"""Qwen HIP-Forge development entry point. One admitted task, seed and physical card per run."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

from agent.hip_forge_generation import generate, save
from agent.hip_forge_usage import COMPLETION_CAP, panel_limit
from agent.hip_forge_runtime import evaluate, read, require, restore, sha, snapshot, verify_safety
from agent.hip_skeleton_agent import LiveBW1000EvaluationEngine, OpenAICompatTransport
from optimization.hip_live_runner import admit_bw1000_compute_card
from optimization.hip_safe_baseline import SPEC
from optimization.jobs import device_slot
from optimization.shape_registry import task_shapes
from runner.contract import ROOT
from scripts.hip_v7_qwen_baseline import CPU, MODEL, URL, contracts, PROTOCOL_SHA


ROLE_PROBES = ("roles", "rewrite", "slot", "live", "fixed")
START_PROBES = ("search", "expand", "undo", "calibrate", "schedule", "catalog", "reduction", "reversal", *ROLE_PROBES)


def deployment(root):
    manifest = root.parent / "deployment.json"
    require(os.environ.get("HIP_FORGE_MANIFEST_SHA256") == sha(manifest), "unverified deployment")
    info = read(manifest)
    for group, directory in (("source", root), ("server", root), ("bundles", root.parent / "sealed")):
        for name, digest in info[group].items():
            path = directory / name
            require(path.is_file() and not path.is_symlink() and sha(path) == digest, f"file drift: {name}")
    if "configs/hip_forge_public_panel.json" in info["source"]:
        from scripts.hip_forge_extension import public_contracts
        return info["commit"], public_contracts()
    record = Path(os.environ["BASE"]) / "protocol_record.json"
    require(sha(record) == PROTOCOL_SHA, "frozen contract drift")
    return info["commit"], contracts(read(record))


def model_check():
    with build_opener(ProxyHandler({})).open(URL + "/models", timeout=10) as resp:
        require([v["id"] for v in json.load(resp)["data"]] == [MODEL], "unexpected model")


def run_generation(engine, args, out, context, transport, safety):
    key = args["task"]
    rows = task_shapes(key)
    begin = time.monotonic()
    # The generator has no safety argument. B is looked up by the supervisor only.
    portfolio, generation = generate(
        engine=engine, transport=transport, rows=rows, mode=args["mode"], out=out / "generation",
        full_check=lambda p, d: evaluate(engine, p, d), max_tokens=args["max_tokens"])
    assisted = portfolio is None
    if assisted:
        portfolio = safety
        receipt, result = evaluate(engine, portfolio, out / "assisted")
        require(result.passed, "verified safety path unavailable on reload")
    else:
        receipt = generation["attempts"][-1]["receipt"]
    marker = out / ("B.json" if assisted else "C0.json")
    identity = snapshot(portfolio, engine.store, marker, receipt=receipt, context=context)
    locked, receipt = restore(marker, engine.store, context=context, allow_assisted=assisted)
    second, result = evaluate(engine, locked, out / "reload", timed=False, reference=read(receipt["report"]))
    require(result.passed and second["candidate_id"] == receipt["candidate_id"], "initial reload failed")
    summary = {"origin": "B" if assisted else "C0", "generation": generation["status"],
               "autonomous_c0_pass": not assisted,
               "attempts": len(generation["attempts"]), "autonomous": not assisted,
               "candidate_id": receipt["candidate_id"], "snapshot_id": identity["snapshot_id"],
               "initial_receipt": receipt, "reload": second, "elapsed": time.monotonic() - begin}
    if args.get("profile_initial"):
        from optimization.hip_forge_profile import collect
        summary["profile"] = collect(engine, receipt, out / "profile")
        summary["elapsed"] = time.monotonic() - begin
    save(out / "origin.json", summary)
    return summary


def check_windows(engine, out, safety):
    """A controlled instrument check, excluded from all model statistics."""
    from agent.hip_skeleton_agent import materialize_candidate_variant
    from optimization.hip_forge_gates import measure, replay
    from optimization.hip_multishape import partition_task_shapes
    from optimization.hip_v7_preflight import preflight_hip_variant_v7

    key = safety.task_key
    require(key == "softmax_v1", "Q04 pilot is Softmax only")
    group = "wide_aligned"
    rows = partition_task_shapes(key, task_shapes(key))[group]
    left, status = evaluate(engine, safety, out / "baseline")
    require(status.passed, "safety evaluation failed")
    variant, _, _ = materialize_candidate_variant(
        task_key=key, regime_id=group, round_idx=1, attempt_tag="control",
        response={"action": "instantiate_skeleton", "knobs_json": "{}"},
        parent_bundle_id=left["candidate_id"])
    gate = preflight_hip_variant_v7(safety.abi, variant, rows)
    require(gate.passed, str(gate.errors))
    right, status = evaluate(engine, safety.with_variant(variant), out / "trial",
                             reference=read(left["report"]))
    require(status.passed, "controlled pilot failed")
    folder = out / "comparison"
    decision = measure(engine, left, right, [r["shape_id"] for r in rows], folder)
    require(replay(folder) == decision, "decision not reproducible")
    return {"test": "five_windows", "controlled": True, "model_requests": 0,
            "baseline": left, "trial": right, "decision": decision}


def check_routing(engine, out, safety, context):
    """Controlled split injection for the delivery and rollback machinery only."""
    from agent.hip_forge_promotion import challenge
    from agent.hip_skeleton_agent import materialize_candidate_variant
    from optimization.hip_geometry_routing import group_shapes, split_portfolio, verify_routes
    from optimization.hip_v7_preflight import preflight_hip_variant_v7

    key = safety.task_key
    require(key == "softmax_v1", "Q05 pilot is Softmax only")
    left, status = evaluate(engine, safety, out / "baseline")
    require(status.passed, "safety evaluation failed")
    verify_routes(safety, read(left["report"]))
    initial = out / "original.json"
    snapshot(safety, engine.store, initial, receipt=left, context=context)
    group, branch = "wide_aligned", "support_rows"
    rule = dict(parent_regime=group, child_regime=branch, expr="M", op=">=", threshold=1024)
    conflict = {r["shape_id"]: "gain" if r["values"][0] >= 1024 else "loss"
                for r in group_shapes(safety)[group]}
    save(out / "controlled.json", {"synthetic_conflict": conflict, "split": rule, "controlled": True})
    inherited = split_portfolio(safety, rule, conflict=conflict)
    variant, _, _ = materialize_candidate_variant(
        task_key=key, regime_id=branch, round_idx=1, attempt_tag="split",
        response={"action": "instantiate_skeleton", "knobs_json": "{}"},
        parent_bundle_id=left["candidate_id"])
    gate = preflight_hip_variant_v7(safety.abi, variant, group_shapes(inherited)[branch])
    require(gate.passed, str(gate.errors))
    proposal = inherited.with_variant(variant)
    outcome = challenge(engine=engine, parent=safety, parent_eval=left, anchor_eval=left,
                        trial=proposal, folder=out / "challenge", context=context, rechecks=1)
    require("parent_pair" in outcome, "missing split evidence")
    final = out / "challenge/confirmed.json" if outcome["promote"] else initial
    portfolio, selected = restore(final, engine.store, context=context, allow_assisted=True)
    _, prior = restore(initial, engine.store, context=context, allow_assisted=True)
    require(prior == left, "lost original snapshot")
    last, status = evaluate(engine, portfolio, out / "final", reference=read(selected["report"]))
    require(status.passed and last["candidate_id"] == selected["candidate_id"], "rollback/restore failed")
    verify_routes(portfolio, read(last["report"]))
    return {"test": "routing", "controlled": True, "model_requests": 0,
            "baseline": left, "final": last, "outcome": outcome}


def check_schedule(engine, out, args, context):
    """Q06 controlled admission exercise. No optimization request or performance claim."""
    from agent.hip_forge_runtime import shared_start
    from agent.hip_forge_schedule import Ledger, Limits, round_limit, selection
    from optimization.hip_geometry_routing import group_shapes

    portfolio, receipt = shared_start(engine, context, args["start"], out, pilot=True)
    groups = group_shapes(portfolio)
    cap = round_limit(len(groups))
    arms = {rid: ["catalog", "rewrite"] for rid in groups}
    limits = Limits(cap, cap * 5, 800000, 3600, 180, 220, 110 * cap, 260 * cap)
    ledger = Ledger(limits)
    first = selection(portfolio, receipt, [], ledger, arms, dual=False)
    require(set(first["groups"]) == set(groups) and first["remaining"] == cap, "initial choices")
    ledger.requests = limits.requests - 1
    remaining = selection(portfolio, receipt, [], ledger, arms, dual=False)
    require(not remaining["groups"] and set(remaining["blocked"].values()) == {"budget"},
            "failure to reserve budget")
    locked, original = restore(out / "start.json", engine.store, context=context)
    ledger.build(final=True)
    last, status = evaluate(engine, locked, out / "final", reference=read(original["report"]))
    require(status.passed and last["candidate_id"] == receipt["candidate_id"], "failed to keep C0")
    return {"controlled": True, "model_requests": 0, "initial": first, "simulated_low_budget": remaining,
            "final": last, "groups": len(groups), "upper_bound": cap}


def check_reversal(engine, out, args, context):
    """Isolate a load-order change on a pre-verified slot. No prompts, search or promotion."""
    from agent.hip_forge_actions import materialize_action
    from agent.hip_forge_search import pilot_slot_start
    from agent.hip_forge_runtime import shared_start
    from analysis.hip_forge_mechanism import difference, reversal
    from optimization.hip_geometry_routing import group_shapes, variant_for
    from optimization.hip_gfx936_library import extract_slots
    from optimization.hip_v7_preflight import preflight_hip_variant_v7

    require(engine.task_key == "add_relu_fp16_v1", "controlled Add+ReLU only")
    initial, receipt = shared_start(engine, context, args["start"], out, pilot=True)
    parent, left = pilot_slot_start(engine, initial, receipt, out, context)
    rid, slot = "large_streaming", "ELEMENTWISE_MAIN_LOOP"
    original = variant_for(parent, rid)
    body = extract_slots(original.hip_source)[slot]["body"]
    # Hoist both interleaved loads into a first loop. Keep all math and guards in the second loop.
    require("it < 2" in body and body.count("av[idx]") == body.count("bv[idx]") == 1,
            "changed controlled parent")
    change = """        uint4 load_a[2], load_b[2];
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            size_t idx = base + static_cast<size_t>(it) * blockDim.x;
            if (idx < n_vec) {
                load_a[it] = av[idx];
                load_b[it] = bv[idx];
            }
        }
""" + body.replace("av[idx]", "load_a[it]").replace("bv[idx]", "load_b[it]")
    response = {"ticket": "controlled", "action": "slot_patch", "slot_id": slot, "replacement_code": change,
                "steps": "Hoist loads; preserve arithmetic.", "risk": "Register pressure."}
    lock = {"regime": rid, "mechanism": "slot_patch/" + slot, "round": 1, "source": original.source_sha256,
            "parent_bundle": left["candidate_id"]}
    v, _ = materialize_action(parent, lock, response, tag="controlled", arm="M", attempt=0)
    save(out / "controlled.json", {"origin": "human_fixture", "response": response, "lock": lock})
    gate = preflight_hip_variant_v7(parent.abi, v, group_shapes(parent)[rid])
    require(gate.passed, str(gate.errors))
    trial = parent.with_variant(v)
    right, status = evaluate(engine, trial, out / "trial", reference=read(left["report"]))
    require(status.passed, "invalid mechanism")
    facts, diff = difference(parent, trial, left=left, right=right, rid=rid, action="slot_patch")
    save(out / "difference.json", {"facts": facts, "source_diff": diff})
    ablation = reversal(engine, parent, trial, left, right, rid, out / "ablation", slot=slot)
    return {"controlled": True, "model_requests": 0, "affected": facts["executed_shapes"],
            "evidence": facts, "reversal": ablation, "formal_performance_eligible": False}


def check_reduction(engine, out, args, context):
    """Cover scalar, paired and packet reads, one wave and multi-wave reductions."""
    from agent.hip_forge_runtime import shared_start
    from optimization.hip_forge_reduction import wave_sum
    from optimization.hip_geometry_routing import group_shapes, verify_routes
    from optimization.hip_v7_preflight import preflight_hip_variant_v7

    require(engine.task_key == "reduce_sum_v1", "reduction pilot only")
    parent, receipt = shared_start(engine, context, args["start"], out, pilot=True)
    tests = []
    for i, (threads, rows, width) in enumerate(((64, 4, 1), (128, 1, 2), (256, 1, 8))):
        trial = parent
        knobs = dict(threads_per_row=threads, rows_per_block=rows, vec_width=width,
                     accum_mode="compensated_fp32")
        for rid, members in group_shapes(parent).items():
            v = wave_sum(rid=rid, turn=1, attempt=i, parent=receipt["candidate_id"], knobs=knobs)
            gate = preflight_hip_variant_v7(parent.abi, v, members)
            require(gate.passed, str(gate.errors))
            trial = trial.with_variant(v)
        result, status = evaluate(engine, trial, out / f"variant-{i}", timed=False,
                                  reference=read(receipt["report"]))
        require(status.passed, str(status.diagnostic))
        graphs = verify_routes(trial, read(result["report"]))
        require(all(g["resources"]["fp64_status"] == 0 for g in graphs.values()),
                "unexpected FP64 in device metadata")
        tests.append({"knobs": knobs, "receipt": result})
    return {"controlled": True, "model_requests": 0, "tests": tests, "formal_performance_eligible": False}


def check_catalog(engine, out, args, context):
    """Two launch variants, full coverage, no timings or model-visible winners."""
    from agent.hip_forge_actions import materialize_action
    from agent.hip_forge_runtime import shared_start
    from optimization.hip_geometry_routing import group_shapes, variant_for, verify_routes
    from optimization.hip_v7_preflight import preflight_hip_variant_v7
    key = engine.task_key
    require(key in ("matmul_v1", "matmul_bias_silu_v1", "softmax_v1", "layernorm_compat_v1"), "pilot scope")
    parent, receipt = shared_start(engine, context, args["start"], out, pilot=True)
    tests = []
    for i in range(2):
        trial = parent
        if "K" in parent.abi.axes:
            pipeline = ("kmajor_prefetch", "kmajor_double_buffer")[i]
            mechanism = "catalog/pipeline=" + pipeline
            cfg = dict(pipeline=pipeline, bm=64, bn=64, bk=32, wm=2, wn=2, group_m=4, kk_dbuf=i)
        else:
            mode = ("half_regs", "two_pass")[i]
            mechanism = "catalog/cache_mode=" + mode
            cfg = dict(threads_per_row=256, rows_per_block=1, vec_width=8, cache_mode=mode)
        for rid, members in group_shapes(parent).items():
            locked = {"regime": rid, "mechanism": mechanism, "source": variant_for(parent, rid).source_sha256,
                      "round": 1, "parent_bundle": receipt["candidate_id"]}
            reply = dict(ticket="test", action="instantiate_skeleton", steps="controlled", risk="correctness", **cfg)
            v, _ = materialize_action(parent, locked, reply, tag="test", arm="K", attempt=i)
            gate = preflight_hip_variant_v7(parent.abi, v, members)
            require(gate.passed, str(gate.errors))
            trial = trial.with_variant(v)
        result, status = evaluate(engine, trial, out / f"variant-{i}", timed=False,
                                  reference=read(receipt["report"]))
        require(status.passed, str(status.diagnostic))
        verify_routes(trial, read(result["report"]))
        tests.append({"knobs": cfg, "receipt": result})
    return {"controlled": True, "model_requests": 0, "tests": tests, "formal_performance_eligible": False}


def worker(args):
    from runner.device import verify_assigned_device
    from agent.hip_forge_protocol import ChargedGenerator, within_budget
    out = Path(args["out"])
    card = read(out / "device-selection.json")["selected"]
    key, pci = args["task"], card["pci_bus_id"]
    require(card["runtime_index"] == args["card"] and os.environ["HLK_FORBID_CTYPE_FALLBACK"] == "1"
            and os.environ["HIP_VISIBLE_DEVICES"] == str(args["card"])
            and verify_assigned_device()["pci_bus_id"] == pci, "incorrect worker binding")
    verification = Path(args["safety"]) / key / "verification.json"
    safety, safety_id, _ = verify_safety(ROOT.parent / "sealed" / key, verification, key, pci)
    engine = LiveBW1000EvaluationEngine(task_key=key, selected_card=card, bound_env=dict(os.environ),
                                       shape_spec=SPEC, cpu_affinity=[CPU[args["card"]]],
                                       holdout_spec=out / "no-holdout")
    from agent.hip_forge_model import registered
    profile = registered(args["model_profile"]) if args.get("model_profile") else None
    transport = OpenAICompatTransport(base_url=URL, model=MODEL, seed=args["seed"], temperature=0.2,
                                      timeout_s=900, max_retries=0, thinking=args.get("thinking"), profile=profile)
    context = {"run_id": out.parent.name + "/" + out.name, "task_key": key, "task_hash": engine.abi.task_hash,
               "pci": pci, "model": MODEL, "seed": args["seed"], "mode": args["mode"],
               "commit": args["commit"], "shape_set_sha256": args["shape_hash"]}
    if args.get("thinking"):
        context["thinking"] = args["thinking"]
    if args["experiment"]=="expand" and args.get("reload_hw_sha256"):
        context["reload_hw_sha256"] = args["reload_hw_sha256"]
    if profile:
        from agent.hip_forge_generation import digest
        context.update(model=profile.model_id, model_profile=args["model_profile"], profile_hash=digest(vars(profile)))
    panel = args.get("index") is not None
    if panel:
        require(pci == args["pci"], "changed panel device")
        context.update(cohort=args["cohort"], index=args["index"])
        if args["experiment"] == "search":
            context["arm"] = args["arm"]
            if args.get("paired_origin_sha256"):
                context["paired_origin_sha256"] = args["paired_origin_sha256"]
            if args.get("p0"):
                context.update(p0=args["p0"],origin_thinking=args["origin_thinking"])
            if args.get("planner"):
                context["planner"] = args["planner"]
            if args.get("c0_separation"):
                context["c0_separation"] = True
    elif args["experiment"] == "calibrate":
        context["arm"] = "M"
    elif args["experiment"] == "fixed":
        context["arm"] = "F"
    elif args["experiment"] == "roles":
        context["arm"] = "K"
    elif args["experiment"] in ("rewrite", "slot", "live"):
        context["arm"] = "M"
        if args["experiment"] != "live":
            context["test_channel"] = args["experiment"]
    from agent.hip_forge_checkpoint import checkpoint, eligible, verify_record
    pin = checkpoint(ROOT.parent, out, context, args["experiment"],
                     os.environ.get("HIP_FORGE_CHECKPOINT_SHA256"))
    if pin and args["experiment"] in ("search", "expand", "undo"):
        parent = Path(args["start"]).resolve(strict=True)
        kind = "generation" if args["experiment"] == "search" else "search"
        require(parent.parents[2] == ROOT.parent and
                verify_record(parent, read(parent/"result.json"), kind) == pin,
                "foreign checkpoint D parent")
    save(out / "context.json", context)
    begin = time.monotonic()
    if panel:
        import signal
        from agent.hip_forge_protocol import BudgetExpired
        bounds = args["allowances"][args["experiment"]]
        def expired(signum, frame):
            save(out / "budget-stop.json", dict(context=context,reason="time",limits=bounds,
                                                formal_performance_eligible=False))
            raise BudgetExpired("maximum card reservation reached")
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, bounds["seconds"])
        if args["experiment"] == "generation":
            transport = ChargedGenerator(transport, bounds, begin)
    if args["experiment"] in ("calibrate", "search"):
        from agent.hip_forge_search import run_search
        from agent.hip_forge_schedule import Limits
        from agent.hip_forge_runtime import shared_start
        if not args.get("p0") and read(Path(args["start"]) / "origin.json")["origin"] != "C0":
            _, baseline = shared_start(engine, context, args["start"], out)
            summary = {"origin": "B", "eligible": False, "receipt": baseline,
                       "ledger": dict(unknown_usage=False, requests=0, tokens=0, builds=0, shape_windows=0)}
        elif panel:
            summary = run_search(engine, transport, args, context, out, Limits(**bounds), start_time=begin)
        else:
            limits = Limits(2, 10, 140000, 2700, 240, 450, 300, 800)
            summary = run_search(engine, transport, dict(args, calibrate=True), context, out, limits, pilot=True)
    elif args["experiment"] == "undo":
        from analysis.hip_forge_mechanism import undo_run
        summary = undo_run(engine, Path(args["start"]).resolve(strict=True), context, out)
    elif args["experiment"] == "expand":
        from scripts.hip_forge_expand import expand
        summary = expand(engine, safety, args["start"], context, out)
    elif args["experiment"] == "reference":
        from analysis.hip_forge_reference import remeasure
        summary = remeasure(engine, Path(os.environ["BASE"]), out)
    elif args["experiment"] == "windows":
        summary = check_windows(engine, out, safety)
    elif args["experiment"] == "routing":
        summary = check_routing(engine, out, safety, context)
    elif args["experiment"] == "catalog":
        summary = check_catalog(engine, out, args, context)
    elif args["experiment"] == "reduction":
        summary = check_reduction(engine, out, args, context)
    elif args["experiment"] == "reversal":
        summary = check_reversal(engine, out, args, context)
    elif args["experiment"] == "schedule":
        summary = check_schedule(engine, out, args, context)
    elif args["experiment"] in ROLE_PROBES:
        from agent.hip_forge_search import check_roles
        summary = check_roles(engine, transport, args, context, out)
    else:
        summary = run_generation(engine, args, out, context, transport, safety)
    spent = time.monotonic() - begin
    extra = {}
    if panel:
        signal.setitimer(signal.ITIMER_REAL, 0)
        usage = transport.accounting() if args["experiment"] == "generation" else summary["ledger"]
        extra.update(usage=usage, within_budget=within_budget(bounds, usage, spent), limits=bounds)
    save(out / "result.json", {"context": context, "initial": summary, "safety_id": safety_id,
                               "safety_verification": sha(verification),
                               "elapsed": spent, "checkpoint_d": pin,
                               "formal_performance_eligible": eligible(args["experiment"], summary,
                                                                    extra.get("within_budget",True),pin), **extra})
    require(extra.get("within_budget", True), "unaccounted cost or budget exceeded")
    print(key, args["experiment"], summary.get("origin"), summary.get("attempts"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--experiment", choices=["generation", "reference", "windows", "routing", *START_PROBES], default="generation")
    parser.add_argument("--start", help="Sealed initial generation directory, same task/seed/card")
    parser.add_argument("--paired-origin-sha256", help="Pin original generation for a developer rollback control")
    parser.add_argument("--reload-hw-sha256", help="Expand an exact developer terminal package without search")
    parser.add_argument("--mode", choices=["raw", "body"], default="body")
    parser.add_argument("--card", type=int, choices=sorted(CPU), required=True)
    sampling = parser.add_mutually_exclusive_group(required=True)
    sampling.add_argument("--seed", type=int)
    sampling.add_argument("--index", type=int, choices=(0, 1, 2))
    parser.add_argument("--arm", choices=("M", "K", "F", "S", "M2"))
    parser.add_argument("--origin-thinking", choices=("on","off","selective"), help="explicit shared generation for ablation")
    parser.add_argument("--planner", choices=("m2", "hw_bottleneck"),
                        help="Pair the legacy and hardware planners on this panel's one autonomous C0")
    parser.add_argument("--c0-separation", action="store_true",
                        help="M2 experimental full-sample comparison against a noisy original graph")
    parser.add_argument("--safety", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-initial", action="store_true")
    parser.add_argument("--thinking", choices=("on", "off","selective"))
    parser.add_argument("--model-profile", help="entry in configs/hip_forge_models.json")
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args(argv)
    require(args.reload_hw_sha256 is None or args.experiment=="expand", "terminal packages only for expansion")
    if args.index is not None and args.arm != "M2" and args.thinking is None:
        args.thinking = "selective"
    if args.experiment == "search" and args.arm != "M2":
        require(args.planner == "hw_bottleneck" and args.thinking, "explicit hardware search required")
    require(not args.origin_thinking or args.experiment == "search" and args.arm != "M2",
            "origin override only applies to paired mainline search")
    if args.max_tokens is None:
        args.max_tokens = panel_limit(args.thinking,args.arm)
    if args.model_profile:
        from agent.hip_forge_model import registered
        registered(args.model_profile)
        require(args.thinking and args.experiment in ("generation","search"), "explicit mode required")
    require((args.experiment in START_PROBES) == bool(args.start), "unexpected or missing starting point")
    commit, tasks = deployment(ROOT)
    require(args.task in tasks and 0 < args.max_tokens <= COMPLETION_CAP, "invalid task or token limit")
    out = args.out.resolve()
    request = {**vars(args), "out": str(out), "safety": str(args.safety.resolve()),
               "commit": commit, "shape_hash": tasks[args.task][1]}
    if args.index is not None:
        from agent.hip_forge_protocol import plan
        request = plan(request)
    else:
        require(args.experiment != "search" and not args.arm and not args.planner
                and args.paired_origin_sha256 is None, "panel requires a sealed sample")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "request-plan.json", request)
    selected, env = admit_bw1000_compute_card(out / "device-selection.json",
                                              preferred_card=args.card, samples=5)
    require(selected["runtime_index"] == args.card, "requested card unavailable")
    if not args.model_profile and args.experiment in ("generation", "search", "calibrate", *ROLE_PROBES):
        model_check()
    pci = selected["pci_bus_id"]
    lock = ROOT.parent.parent / (".card-" + pci.replace(":", "_") + ".lock")
    env["HLK_FORBID_CTYPE_FALLBACK"] = "1"
    with device_slot(lock) as slot:
        cmd = ["taskset", "-c", str(CPU[args.card]), sys.executable, "-B", "-c",
               "import json,sys; from scripts.hip_forge import worker; worker(json.load(sys.stdin))"]
        subprocess.run(cmd, cwd=ROOT, input=json.dumps(request), text=True,
                       env=env, pass_fds=(slot,), check=True)


if __name__ == "__main__":
    main()
