"""Execution receipts and recoverable, immutable HIP-Forge portfolio snapshots."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_skeleton_agent import GateOutcome
from optimization.candidates import CandidateStore
from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, initialize_portfolio_from_generated_hip, register_portfolio_bundle,
)
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_safe_baseline import SPEC, build_safe_portfolio
from scripts.hip_safe_baseline import check_report, evaluation_record, load_safe_bundle
from scripts.hip_v7_qwen_baseline import wall_values


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot(portfolio, store, path, *, receipt, context):
    """Keep the executable bundle and the lineage in distinct content checks."""
    bundle = register_portfolio_bundle(store, portfolio, shape_spec=SPEC)
    require(receipt["candidate_id"] == bundle.id and receipt["status"] == "provisional_pass",
            "cannot seal unverified portfolio")
    payload = {"context": context, "candidate_id": bundle.id, "manifest": bundle.manifest_sha256,
               "portfolio": portfolio.to_summary_dict(), "receipt": receipt,
               "parents": {k: v.parent_regime_source for k, v in portfolio.variants.items()}}
    data = {**payload, "snapshot_id": digest(payload)}
    save(path, data)
    return data


def restore(path, store, *, context, allow_assisted=False, read_only=False):
    data = read(path)
    stamp = data.pop("snapshot_id")
    require(stamp == digest(data) and data["context"] == context, "snapshot identity mismatch")
    meta = data["portfolio"]
    key = context["task_key"]
    abi = build_task_abi_contract(key, shape_spec=SPEC)
    bundle = store.load(data["candidate_id"], task_key=key, task_hash=abi.task_hash)
    receipt = data["receipt"]
    require(bundle.manifest_sha256 == data["manifest"] and bundle.id == receipt["candidate_id"]
            and receipt["status"] == "provisional_pass" and receipt["pci"] == context["pci"]
            and sha(receipt["report"]) == receipt["report_sha256"], "changed snapshot evidence")
    require(meta["task_key"] == key and meta["abi"] == abi.to_dict(), "changed snapshot ABI")
    variants = {}
    for rid, item in meta["variants"].items():
        source = bundle.files["kernels/" + rid + ".hip"].decode()
        if hashlib.sha256(source.encode()).hexdigest() != item["source_sha256"]:
            source = source.removesuffix("\n")
        v = HIPRegimeVariant(rid, source, HIPLaunchSpec.from_dict(item["launch_spec"]), item["primitive_id"],
                             data["parents"][rid], item["round_index"])
        require(v.source_sha256 == item["source_sha256"], "snapshot source drift")
        variants[rid] = v
    if meta["g0_candidate_id"] == "generated_c0_from_scratch":
        base = initialize_portfolio_from_generated_hip(key, abi, variants["__default__"], shape_spec=SPEC)
    else:
        require(allow_assisted, "assisted portfolio forbidden")
        base = build_safe_portfolio(key)
        require(base.variants["__default__"] == variants["__default__"], "safety anchor changed")
    portfolio = replace(base, variants=variants, custom_splits=tuple(meta["custom_splits"]))
    require(portfolio.to_summary_dict() == meta, "changed portfolio metadata")
    if read_only:
        from optimization.hip_multishape import synthesize_candidate_files
        require(synthesize_candidate_files(portfolio) == bundle.files, "foreign origin content changed")
    else:
        require(register_portfolio_bundle(store, portfolio, shape_spec=SPEC).id == bundle.id,
                "cannot reproduce portfolio")
    return portfolio, receipt


def portable_inputs(inputs):
    """Validate a complete manifest locally, then compare all fields except the deployment prefix."""
    manifest = Path(inputs["manifest"])
    require(sha(manifest) == inputs["manifest_sha256"], "changed manifest")
    doc = read(manifest)
    require(doc["cases"] and doc["cases"] == inputs["cases"]
            and doc["generator_sha256"] == inputs["generator_sha256"]
            and doc["torch"] == inputs["generator_torch"], "incomplete input record")
    for name, row in doc["cases"].items():
        file = Path(row["file"])
        require(file == manifest.parent / (name + ".pt") and row["input_sha256"]
                and sha(file) == row["file_sha256"], "invalid input bytes")
        row["file"] = file.name
    return digest(doc)


def shared_start(engine, context, folder, out, *, pilot=False):
    """Reopen only a validated Q03 origin, never another arm's final candidate."""
    from runner.contract import ROOT
    from optimization.hip_geometry_routing import verify_routes

    path = Path(folder).resolve(strict=True)
    if context.get("paired_origin_sha256"):
        require(sha(path / "result.json") == context["paired_origin_sha256"], "changed paired generation")
    origin_run = read(path / "result.json")
    old = read(path / "context.json")
    origin = read(path / "origin.json")
    require(read(path / "request-plan.json")["experiment"] == "generation"
            and origin_run["context"] == old and origin_run["initial"] == origin,
            "not an original generation")
    require(all(old[k] == context[k] for k in
                ("task_key", "task_hash", "model", "mode", "seed", "shape_set_sha256", "pci")),
            "cross-task, mode, seed or PCI")
    require(old.get("profile_hash") == context.get("profile_hash"), "changed provider profile")
    depot = path.parents[2]
    require(path.parents[1].name == "observations" and depot.parent == ROOT.parent.parent,
            "unrecognized evidence root")
    same = old["commit"] == context["commit"] and depot == ROOT.parent
    matched = context.get("arm") == "M2" and not pilot
    require(same or pilot or matched, "shared C0 must come from this deployment")
    assisted = not origin["autonomous"]
    require(origin["origin"] == ("B" if assisted else "C0"), "ambiguous start")
    marker = path / (origin["origin"] + ".json")
    require(read(marker)["snapshot_id"] == origin["snapshot_id"], "unbound origin")
    portfolio, receipt = restore(marker, CandidateStore(depot / "repo/results/source_candidates"),
                                 context=old, allow_assisted=assisted, read_only=not same)
    require(not portfolio.custom_splits and set(portfolio.variants) == {"__default__"}
            and receipt == origin["initial_receipt"] and origin["candidate_id"] == receipt["candidate_id"],
            "unexpected optimized start")
    reload = origin["reload"]
    require(reload["candidate_id"] == receipt["candidate_id"] and sha(reload["report"]) == reload["report_sha256"]
            and reload["status"] == "provisional_pass", "missing C0 verification")
    previous = read(receipt["report"])
    check_repeat(previous, read(reload["report"]))
    if not same:
        receipt, status = evaluate(engine, portfolio, out / ("matched-c0" if matched else "pilot-baseline"))
        require(status.passed and receipt["candidate_id"] == origin["candidate_id"]
                and portable_inputs(read(receipt["report"])["inputs"]) == portable_inputs(previous["inputs"]),
                "unmatched starting point")
        if matched:
            require(verify_routes(portfolio, previous) == verify_routes(portfolio, read(receipt["report"])),
                    "changed C0 code or launch")
    else:
        record = evaluation_record(portfolio, engine.store.load(receipt["candidate_id"]))
        for side in (receipt, reload):
            check_report(read(side["report"]), record, context["pci"], Path(side["report"]).parent,
                         timed=side["timed"])
    verify_routes(portfolio, read(receipt["report"]))
    frozen = out / "start.json"
    snapshot(portfolio, engine.store, frozen, receipt=receipt, context=context)
    save(out / "provenance.json", {"path": str(path), "origin": origin["origin"],
                                   "identical_deployment": same, "source_hash": sha(marker),
                                   "snapshot_id": origin["snapshot_id"], "pilot": pilot})
    return restore(frozen, engine.store, context=context, allow_assisted=assisted)


def verify_safety(folder, verification, key, pci):
    """Bind a previously verified B to its two real reports before use."""
    portfolio, bundle, manifest = load_safe_bundle(folder, key)
    v = read(verification)
    require(v["ready"] is True and v["status"] == "provisional_pass" and not v["autonomous"]
            and v["origin"] == "safe_baseline" and not v["formal_performance_eligible"]
            and v["device_pci"] == pci and v["task_key"] == key
            and v["candidate_id"] == bundle.id and v["baseline_sha256"] == sha(folder / "baseline.json"),
            "unverified B or mismatched PCI")
    require([row["stage"] for row in v["runs"]] == ["initial", "reload"], "incomplete B checks")
    previous = None
    for row in v["runs"]:
        stage = verification.parent / row["stage"]
        rp = Path(row["report"])
        require(read(stage / "checks.json") == row and sha(rp) == row["report_sha256"],
                "changed B receipt")
        report = read(rp)
        require(report["run_id"] == row["run_id"], "changed B run")
        check_report(report, manifest, pci, rp.parent)
        probes = row["probes"]
        require(all(probes[t]["status"] == "provisional_pass" for t in ("tail_probe", "uniform"))
                and probes["uniform"]["old_output_unchanged"] is True
                and probes["uniform"]["same_input_addresses"] is True, "incomplete B tail")
        if key == "matmul_bias_silu_v1":
            require(all(probes["rounding"][k]["passed"] for k in ("product", "bias")), "rounding probe")
        if previous is not None:
            check_repeat(previous, report)
        previous = report
    return portfolio, bundle.id, previous


def check_repeat(previous, report):
    require(report["run_id"] != previous["run_id"] and all(
        previous[field] == report[field] for field in
        ("environment_id", "runner_hash", "inputs", "runtime", "device", "environment_current",
         "task_hash", "shape_set_sha256", "tolerance_record", "timing_protocol_id")
    ), "reused run or mismatched environment, inputs or protocol")


def evaluate(engine, portfolio, folder, *, timed=True, reference=None):
    """Validate the actual dispatcher, published source, complete domain and input identity."""
    bundle = register_portfolio_bundle(engine.store, portfolio, shape_spec=SPEC)
    record = evaluation_record(portfolio, bundle)
    report, path = engine.evaluator.run_evaluate_cli(bundle.id, folder, check_only=not timed)
    if path is None:
        raise RuntimeError("missing evaluation receipt: " + str(report.get("error", ""))[-500:])
    if report["status"] != "provisional_pass":
        if report["status"] in ("compile_fail", "compile_failed"):
            return None, GateOutcome(False, "gate1_compile", str(report.get("error", "compile error"))[-1400:])
        if report["status"] in ("numeric_fail", "interface_fail", "invalid_output"):
            cases = report.get("correctness", {}).get("cases", [])
            failed = [x for x in cases if x.get("status") != "provisional_pass"]
            public = [{k: x.get(k) for k in ("shape_id", "pattern", "status", "bad_element_count",
                                              "max_abs_error", "reason")} for x in failed[:2]]
            return None, GateOutcome(False, "gate2_published", report["status"] + " " + str(public))
        raise RuntimeError(f"evaluation stopped: {report['status']} at {path}")
    pci = engine.evaluator.bound_pci
    check_report(report, record, pci, path.parent, timed=timed)
    if reference is not None:
        check_repeat(reference, report)
    rr = read(folder / "eval_receipt.json")
    require(rr["report_sha256"] == sha(path) and rr["candidate_id"] == bundle.id
            and rr["device_pci"] == pci and rr["check_only"] is (not timed), "receipt drift")
    receipt = {"candidate_id": bundle.id, "pci": pci, "run_id": report["run_id"],
               "report": str(path), "report_sha256": rr["report_sha256"], "status": report["status"],
               "input_hash": report["inputs"]["manifest_sha256"], "environment_id": report["environment_id"],
               "cases": len(report["correctness"]["cases"]), "timed": timed}
    if timed:
        receipt["wall"] = wall_values(report, {r["shape_id"] for r in record["domain"]})
    save(folder / "verified.json", receipt)
    return receipt, GateOutcome(True)
