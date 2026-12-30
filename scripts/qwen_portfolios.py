"""Prepare and verify a portable Qwen source bank. Never starts an evaluation or calls a model."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

from optimization.candidates import CandidateStore, task_contract_hash
from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, MultiShapePortfolio, synthesize_candidate_files,
)
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.confirm_qwen_stability import HOLDOUT, route
from scripts.run_qwen_families import FUSED, REDUCE
from scripts.run_qwen_matrix import PREVIOUS, TASK
from scripts.run_qwen_stability import (
    MODEL, ROOT, SPEC, check_scan, digest, import_bundle, read, require, save,
)

PREVIOUS_IDS = {
    "rmsnorm_v1": "61b7917f1324ed8e29e0ed19b9c76733f94bf43344115da937b6784672304377",
    "residual_rmsnorm_v1": "f4d1c8ea932898f6e7dc7be781cc9b5170ba1c35e2b520cfedc374cc54289567",
}
ARMS = ("pilot", "candidate")
STAGES = {TASK: "edge", FUSED: "fused", REDUCE: "packed"}


def task_list():
    names = [t["task_key"] for t in load_shape_spec(ROOT / SPEC)["tasks"]]
    require(len(names) == len(set(names)) == 10, "expected ten different tasks")
    return names


def rebuild(store, task, candidate_id):
    contract = task_contract_hash(task, SPEC)
    b = store.load(candidate_id, task_key=task, task_hash=contract)
    text = b.files["hip_portfolio_config.py"].decode()
    meta = ast.literal_eval(text.split("PORTFOLIO_META =", 1)[1].strip())
    require(meta["task_key"] == task and meta["task_hash"] == contract
            and meta["regime_mode"] == "prior" and "__default__" in meta["variants"],
            "unbound routing metadata")
    variants = {k: HIPRegimeVariant(k, b.files[v["hip_file"]].decode(),
                                   HIPLaunchSpec.from_dict(v["launch_spec"]), v["primitive_id"],
                                   round_index=v["round_index"]) for k, v in meta["variants"].items()}
    p = MultiShapePortfolio(task_key=task, task_hash=contract, shape_spec_version=meta["shape_spec_version"],
        g0_candidate_id=meta["g0_candidate_id"], g0_source_py=b.files["g0_fallback.py"].decode(),
        abi=build_task_abi_contract(task, shape_spec=SPEC), variants=variants,
        custom_splits=tuple(meta["custom_splits"]), regime_mode=meta["regime_mode"])
    require(synthesize_candidate_files(p) == b.files, "source package cannot be reproduced byte for byte")
    return p, b


def inspect(store, task, candidate_id):
    p, b = rebuild(store, task, candidate_id)
    launches = {}
    for spec in (SPEC, HOLDOUT):
        for row in task_shapes(task, spec=load_shape_spec(ROOT / spec)):
            v = route(p, row)
            launch = v.launch_spec.resolve_for_dims(p.abi.axes, row["values"], len(p.abi.args))
            launches[row["shape_id"]] = {"regime": v.regime_id, "source": v.source_sha256, "launch": launch}
    require(len(launches) == 12, "missing routes")
    return {"id": candidate_id, "manifest": b.manifest_sha256, "task_hash": p.task_hash,
            "splits": list(p.custom_splits), "variants": len(p.variants), "routes": launches}


def copy_from(src, dest, task, cid):
    _, b = rebuild(src, task, cid)
    target = dest.directory / cid
    if not target.exists():
        b.materialize(target)
    require(dest.load(cid, task_key=task, task_hash=task_contract_hash(task, SPEC)).files == b.files,
            "different stored bytes")


def build(out, summary):
    out.mkdir(parents=True, exist_ok=False)
    require(summary["schema"] == "qwen-deep-v1" and not summary["formal_performance_eligible"],
            "not a development readout")
    bank = CandidateStore(out / "sources")
    old = CandidateStore(PREVIOUS.parent / "repo/results/source_candidates")
    current = CandidateStore()
    records = {}
    for task in task_list():
        prior = import_bundle(task, "history", bank)
        if task in PREVIOUS_IDS:
            choice = PREVIOUS_IDS[task]
            conf = PREVIOUS / "confirmation" / task
            require(read(conf / "result.json")["status"] == "confirmed_changes"
                    and read(conf / "main.json")["mixed"]["id"] == choice, "unconfirmed route")
            copy_from(old, bank, task, choice)
            origin = "previous_confirmation"
        elif task in STAGES:
            stage = summary[STAGES[task]]
            choice = stage["selected_id"]
            if task == TASK and not stage["confirmed"]:
                require(summary["matrix"]["confirmed"], "no confirmed matrix combination")
            if task == REDUCE:
                require(stage["confirmed"], "no confirmed fast reduction")
            copy_from(current, bank, task, choice)
            origin = STAGES[task] if stage["confirmed"] else "retained_parent"
        else:
            choice = import_bundle(task, "parent", bank)["id"]
            origin = "v9_final_pass"
        pair = {arm: inspect(bank, task, cid) for arm, cid in zip(ARMS, (prior["id"], choice))}
        records[task] = {"origin": origin, "pilot_trajectory": prior["trajectory_sha256"], **pair}
    check_scan(out)
    save(out / "index.json", {"schema": "qwen-source-bank-v1", "model": MODEL, "tasks": records,
         "main_spec": digest(ROOT / SPEC), "regression_spec": digest(ROOT / HOLDOUT),
         "formal_performance_eligible": False, "performance_measured": False})


def verify(out):
    data = read(out / "index.json")
    require(data["schema"] == "qwen-source-bank-v1" and data["model"] == MODEL
            and data["formal_performance_eligible"] is False and data["performance_measured"] is False
            and set(data["tasks"]) == set(task_list()) and data["main_spec"] == digest(ROOT / SPEC)
            and data["regression_spec"] == digest(ROOT / HOLDOUT), "unbound index")
    store = CandidateStore(out / "sources")
    expected = set()
    for task, pair in data["tasks"].items():
        for arm in ARMS:
            cid = pair[arm]["id"]
            expected.add(cid)
            require(inspect(store, task, cid) == pair[arm], "routing mismatch")
    require({p.name for p in store.directory.iterdir()} == expected, "unexpected bundle")
    check_scan(out)
    return len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--build-from", type=Path)
    args = parser.parse_args()
    if args.build_from:
        build(args.bank, read(args.build_from))
    print("Verified packages:", verify(args.bank))
