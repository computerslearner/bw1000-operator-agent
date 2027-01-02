"""Q02: seal one HIP safety source offline or explicitly verify it on BW1000."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from optimization.candidates import CandidateStore, SourceCandidate, sha256, valid_digest
from optimization.hip_multishape import (
    MultiShapePortfolio, classify_operator_shape, register_portfolio_bundle, synthesize_candidate_files,
)
from optimization.hip_safe_baseline import (
    SPEC, build_safe_portfolio, tail_dims,
)
from optimization.shape_registry import task_shapes
from runner.contract import ROOT
from runner.task_registry import get_task_adapter
from runner.weekly import v2_lifecycle


def _save(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def evaluation_record(portfolio: MultiShapePortfolio, bundle: SourceCandidate) -> dict:
    """Expected inputs and compiled bytes, following the dispatch on every geometry."""
    key = portfolio.task_key
    if bundle.files != synthesize_candidate_files(portfolio) or bundle.manifest["parent_id"] is not None:
        raise ValueError("bundle differs from the reviewed portfolio")
    adapter = get_task_adapter(key)
    cases, policy = adapter.load_contract("all", shape_spec=SPEC)
    domain = task_shapes(key)
    def translation_unit(row):
        route = classify_operator_shape(key, row["values"], custom_splits=portfolio.custom_splits,
                                        regime_mode=portfolio.regime_mode)["regime_id"]
        variant = portfolio.variants.get(route, portfolio.variants["__default__"])
        header = portfolio.abi.render_abi_preamble(row["values"], variant.launch_spec.symbol)
        return header.encode() + b"\n" + bundle.files[f"kernels/{variant.regime_id}.hip"]

    return {
        "task_key": key, "task_hash": portfolio.task_hash, "abi": portfolio.abi.to_dict(),
        "shape_set_sha256": policy["shape_set_sha256"], "domain": domain,
        "expected_source_sha256": {r["shape_id"]: sha256(translation_unit(r)) for r in domain},
        "case_ids": [row["case_id"] for row in cases] + [v2_lifecycle(adapter.task, SPEC)["case_id"]],
        "tail_dims": list(tail_dims(portfolio.abi)), "tolerance": policy["tolerance"],
        "candidate_id": bundle.id, "manifest_sha256": bundle.manifest_sha256,
    }


def _manifest(portfolio: MultiShapePortfolio, bundle: SourceCandidate) -> dict:
    variant = portfolio.variants["__default__"]
    return {
        **evaluation_record(portfolio, bundle),
        "schema": "hip-safe-b-v1", "origin": "safe_baseline", "autonomous": False,
        "source_sha256": bundle.manifest["files"]["kernels/__default__.hip"],
        "launch": variant.launch_spec.to_dict(),
        "compiler": {"target": "gfx936", "driver": "hipcc",
                     "flags": ["--genco", "-O3", "-std=c++17", "--offload-arch=gfx936"],
                     "backend_sha256": sha256((ROOT / "optimization/hip_compiler.py").read_bytes())},
        "gate0": "passed", "gate1": "not_run", "gate2": "not_run", "ready": False,
        "formal_performance_eligible": False,
    }


def load_safe_bundle(folder: Path, key: str) -> tuple[MultiShapePortfolio, SourceCandidate, dict]:
    """Validate bytes and the current contract before executing even the dispatcher."""
    record = json.loads((folder / "baseline.json").read_bytes())
    portfolio = build_safe_portfolio(key)
    bundle = CandidateStore(folder / "bundles").load(
        record["candidate_id"], task_key=key, task_hash=portfolio.task_hash,
    )
    expected = _manifest(portfolio, bundle)
    if json.dumps(record, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("safety manifest or execution contract changed")
    return portfolio, bundle, record


def prepare(key: str, folder: Path) -> dict:
    portfolio = build_safe_portfolio(key)
    folder.mkdir(parents=True, exist_ok=False)
    store = CandidateStore(folder / "bundles")
    bundle = register_portfolio_bundle(store, portfolio, shape_spec=SPEC)
    _save(folder / "baseline.json", _manifest(portfolio, bundle))
    return load_safe_bundle(folder, key)[2]


def _require(condition, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def check_report(report: dict, record: dict, pci: str, report_dir: Path, *, timed: bool = False) -> None:
    """Reject a passing summary if a shape, input, probe or native launch is missing."""
    key = record["task_key"]
    rows, _ = get_task_adapter(key).load_contract("all", shape_spec=SPEC)
    _require(report["status"] == "provisional_pass" and report["is_fixture"] is False
             and report["scope_selection"] == "all"
             and report["timing"]["status"] == ("diagnostic_measured" if timed else "not_run")
             and report["source_candidate_id"] == record["candidate_id"]
             and report["source_manifest_sha256"] == record["manifest_sha256"]
             and report["task_key"] == key and report["task_hash"] == record["task_hash"]
             and report["device"]["pci_bus_id"] == pci
             and report["precision_settings"]["mcpu"] == "gfx936"
             and report["shape_set_sha256"] == record["shape_set_sha256"]
             and report["tolerance_record"] == record["tolerance"], "wrong evaluation or identity")
    shapes = {row["shape_id"]: row["values"] for row in record["domain"]}
    builds = report["compile"]["shapes"]
    _require(report["compile"]["status"] == "passed"
             and all(b["status"] == "passed" and b["launch_backend"] == "prepared" for b in builds)
             and sorted(b["shape"] if "shape" in b else [b["N"]] for b in builds) == sorted(shapes.values()),
             "incomplete native compilation")
    for sid, dims in shapes.items():
        build = next(b for b in builds if b.get("shape", [b.get("N")]) == dims)
        source = Path(build["generated_source"]).resolve()
        _require(source.parent == (report_dir / "generated").resolve()
                 and sha256(source.read_bytes()) == record["expected_source_sha256"][sid],
                 f"compiled source differs for {sid}")
    covered = report["coverage"]
    _require(len(covered) == len(shapes) and {r["shape_id"] for r in covered} == set(shapes)
             and all(r["correctness_status"] == "provisional_pass" and r["ordinary_cases"] == 2
                     and r["values"] == shapes[r["shape_id"]] for r in covered), "incomplete coverage")
    checks = report["correctness"]["cases"]
    by_id = {row["case_id"]: row for row in checks}
    inputs = report["inputs"]["cases"]
    _require(set(inputs) == set(record["case_ids"])
             and all(valid_digest(item["input_sha256"]) for item in inputs.values()), "missing input evidence")
    _require(report["correctness"]["status"] == "provisional_pass"
             and sorted(row["case_id"] for row in checks) == sorted(record["case_ids"])
             and all(row["status"] == "provisional_pass" for row in checks), "missing or failed case")
    for row in rows:
        case = by_id[row["case_id"]]
        _require(all(case[k] == row[k] for k in ("shape_id", "values", "pattern", "seed")),
                 "case binding changed")
        if key == "softmax_v1":
            _require(case["softmax_rows"]["passed"] is True, "invalid probability row")
        if key == "residual_rmsnorm_v1" and row["values"] == [1, 128]:
            _require(case["residual_rounding"]["passed"] is True, "missing residual rounding")
    life = by_id[record["case_ids"][-1]]
    _require(life["pattern"] == "lifecycle" and life["same_input_addresses"] is True
             and life["old_output_unchanged"] is True, "lifecycle failed")


def _extra_checks(bundle: SourceCandidate, record: dict, folder: Path) -> dict:
    """Use the reloaded HIP dispatcher for an unseen tail and exact C/D witnesses."""
    import torch
    from optimization.rounding_audit import check_outputs
    from runner.compiler import load_candidate
    from runner.weekly import check_call, check_lifecycle, softmax_row_check

    key = record["task_key"]
    task = get_task_adapter(key).task
    entry = bundle.materialize(folder / "probe-source")
    module = load_candidate(entry, source_root=entry.parent)
    dims = record["tail_dims"]
    tolerance = {k: record["tolerance"][k] for k in ("atol", "rtol")}

    def build(shape):
        kernel = module.build(*shape)
        _require(kernel.__hcu_launch_backend__ == "prepared", "native launcher required")
        _save(folder / ("graph-" + "x".join(map(str, shape)) + ".json"), kernel.__hcu_device_graph__)
        return kernel

    kernel = build(dims)

    def invoke(*values):
        output = torch.full(task.output_shape(values), float("nan"), device=values[0].device,
                            dtype=getattr(torch, task.output_dtype))
        kernel(*values, output)
        if key == "softmax_v1":
            _require(softmax_row_check(output)["passed"], "invalid tail probabilities")
        return output

    probes = {}
    for pattern in ("tail_probe", "uniform"):
        row = dict(zip(task.dimensions, dims), pattern=pattern, seed=2026)
        inputs = tuple(t.to("cuda") for t in task.reference.make_inputs(row))
        check = check_call if pattern == "tail_probe" else check_lifecycle
        probes[pattern] = check(task, invoke, inputs, **tolerance)
        _require(probes[pattern]["status"] == "provisional_pass", f"tail {pattern}: {probes[pattern]}")
    if key == "matmul_bias_silu_v1":
        checks = check_outputs(build((16, 16, 16)))
        _require(set(checks) == {"product", "bias"} and all(c["passed"] for c in checks.values()),
                 "C/D intermediate rounding failed")
        probes["rounding"] = checks
    return probes


def _verify_twice(folder: Path, out: Path, record: dict, evaluator) -> list[dict]:
    key = record["task_key"]
    runs = []
    first = None
    for label in ("initial", "reload"):
        portfolio, bundle, current = load_safe_bundle(folder, key)
        _require(current == record, "source package changed between evaluations")
        registered = register_portfolio_bundle(CandidateStore(), portfolio, shape_spec=SPEC)
        _require(registered.id == bundle.id, "published candidate differs from sealed source")
        stage = out / label
        stage.mkdir()
        report, path = evaluator.run_evaluate_cli(registered.id, stage, check_only=True)
        _require(path is not None and report["status"] == "provisional_pass",
                 f"{label} failed: {report.get('status')} (see {stage})")
        check_report(report, record, evaluator.bound_pci, path.parent)
        if first is not None:
            _require(report["run_id"] != first["run_id"]
                     and all(report[field] == first[field] for field in
                             ("environment_id", "runner_hash", "inputs", "runtime", "device", "environment_current")),
                     "reload reused a run or changed the inputs, device or environment")
        first = report
        probes = _extra_checks(bundle, record, stage)
        runs.append({"stage": label, "run_id": report["run_id"], "report": str(path),
                     "report_sha256": sha256(path.read_bytes()), "probes": probes})
        _save(stage / "checks.json", runs[-1])
    return runs


def _bound_verification(request: dict) -> None:
    """Run both passes in a fresh interpreter that inherited the selected HIP mask."""
    from optimization.hip_live_runner import LiveBW1000EvaluatorBackend
    from runner.device import verify_assigned_device

    folder, out = Path(request["folder"]), Path(request["out"])
    key = request["task_key"]
    card = json.loads((out / "device-selection.json").read_bytes())["selected"]
    _require(os.environ.get("HIP_VISIBLE_DEVICES") == str(card["runtime_index"])
             and os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1"
             and os.environ.get("HLK_DEVICE_PCI") == card["pci_bus_id"] == request["device_pci"],
             "worker device binding mismatch")
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=key, selected_card=card, env=dict(os.environ), shape_spec=SPEC, cpu_affinity=(),
    )
    _require(verify_assigned_device()["pci_bus_id"] == evaluator.bound_pci, "wrong probe device")
    _, _, record = load_safe_bundle(folder, key)
    _require(record["candidate_id"] == request["candidate_id"]
             and sha256((folder / "baseline.json").read_bytes()) == request["baseline_sha256"],
             "source changed before worker launch")
    _verify_twice(folder, out, record, evaluator)


def verify_on_card(key: str, folder: Path, out: Path, *, card_index: int | None = None) -> None:
    """Explicit CLI path only. No timing, model invocation, retries or automatic dispatch."""
    from optimization.hip_live_runner import admit_bw1000_compute_card
    from optimization.jobs import device_slot

    out.mkdir(parents=True, exist_ok=False)
    result = {"task_key": key, "origin": "safe_baseline", "autonomous": False,
              "formal_performance_eligible": False, "ready": False}
    try:
        _, _, record = load_safe_bundle(folder, key)
        result["candidate_id"] = record["candidate_id"]
        result["baseline_sha256"] = sha256((folder / "baseline.json").read_bytes())
        selection = out / "device-selection.json"
        card, env = admit_bw1000_compute_card(selection, preferred_card=card_index, samples=5)
        _require(card_index is None or card["runtime_index"] == card_index,
                 "requested card unavailable; refusing to move to another lane")
        pci = card["pci_bus_id"]
        result["device_pci"] = pci
        lock = ROOT / "results/source_optimization" / (".card-" + pci.replace(":", "_") + ".lock")
        with device_slot(lock) as slot:
            env["HLK_FORBID_CTYPE_FALLBACK"] = "1"
            # HIP can cache the visible devices at import time, before torch reports initialization.
            request = {**result, "folder": str(folder.resolve()), "out": str(out.resolve())}
            subprocess.run(
                [sys.executable, "-B", "-c",
                 "import json,sys; from scripts.hip_safe_baseline import _bound_verification; "
                 "_bound_verification(json.load(sys.stdin))"],
                env=env, cwd=ROOT, check=True, text=True, input=json.dumps(request),
                pass_fds=(slot,),
            )
            result["runs"] = [json.loads((out / stage / "checks.json").read_bytes())
                              for stage in ("initial", "reload")]
        result.update(status="provisional_pass", ready=True)
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        _save(out / "verification.json", result)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    from optimization.shape_registry import load_shape_spec
    parser.add_argument("--task", choices=[r["task_key"] for r in load_shape_spec()["tasks"]], required=True)
    parser.add_argument("--out", type=Path, required=True, help="new, unused output directory")
    parser.add_argument("--verify-on-card", type=Path, metavar="SEALED_FOLDER",
                        help="explicitly use BW1000 for a previously prepared source package")
    parser.add_argument("--card", type=int, choices=range(4, 8),
                        help="require this exact card after admission (no fallback)")
    args = parser.parse_args(argv)
    if args.verify_on_card is None:
        if args.card is not None:
            parser.error("--card requires --verify-on-card")
        record = prepare(args.task, args.out)
        print(f"{args.task}: {record['candidate_id']} Gate 0 only, device verification pending")
    else:
        verify_on_card(args.task, args.verify_on_card, args.out, card_index=args.card)
        print(f"{args.task}: device checks passed, see {args.out / 'verification.json'}")


if __name__ == "__main__":
    main()
