"""Verify both FP16 rounding boundaries on the exact compiled MatMul+Bias+SiLU package."""
import argparse
import json
import os
from pathlib import Path

TASK = "matmul_bias_silu_v1"
SHAPE = "16x16x16"
# a, b, bias, contract output, output when the named rounding step is skipped
WITNESSES = {
    "product": [-0.255615234375, -0.68359375, -0.043670654296875, 0.06976318359375, 0.06982421875],
    "bias": [0.5810546875, 0.69775390625, 0.732421875, 0.861328125, 0.86181640625],
}


def check_outputs(invoke):
    import torch
    result = {}
    for name, (left, right, bias_value, expected, counterexample) in WITNESSES.items():
        a = torch.zeros((16, 16), device="cuda", dtype=torch.float16)
        b = torch.zeros_like(a)
        bias = torch.zeros(16, device="cuda", dtype=torch.float16)
        a[0,0], b[0,0], bias[0] = left, right, bias_value
        dot = a.float() @ b.float()
        pre = dot.half().float() + bias.float()
        after_rounding = torch.nn.functional.silu(pre.half().float()).half()
        if name == "product":
            altered = torch.nn.functional.silu((dot + bias.float()).half().float()).half()
        else:
            altered = torch.nn.functional.silu(pre).half()
        if after_rounding[0,0].item() != expected or altered[0,0].item() != counterexample:
            raise ValueError("device reference failed to distinguish the rounding witness")
        out = torch.full_like(a, float("nan"))
        invoke(a, b, bias, out)
        actual = out[0,0].item()
        result[name] = {"expected":expected, "omit_named_rounding":counterexample,
                        "observed":actual if torch.isfinite(out[0,0]).item() else None,
                        "passed":bool(torch.equal(out,after_rounding)),
                        "different_elements":int(torch.count_nonzero(out != after_rounding).item())}
    return result


def check_device(package_path):
    import torch
    from runner.device_package import LaunchGraph
    torch.set_num_threads(1)
    package = json.loads(package_path.read_bytes())
    case = package["cases"][SHAPE]
    graph = LaunchGraph(case["graph"], case["io"])
    print("ROUNDING_RESULT="+json.dumps(check_outputs(graph),allow_nan=False))


def audit(study):
    from analysis.study_summary import verified
    from optimization.device_worker import CACHE, container, run_container
    from optimization.jobs import device_slot
    from runner.observation import digest
    from runner.process import save
    from runner.device_package import PACKAGES
    root = study/"rounding-audit"
    root.mkdir(exist_ok=True)
    path = root/"registration.json"
    spec = {"task":TASK,"shape":SHAPE,"witnesses":WITNESSES,"code_sha256":digest(Path(__file__)),
            "scope":"independent post-hoc contract check","study_sha256":digest(study/"protocol.json")}
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError("rounding audit registration changed")
    if not path.exists():
        save(path,spec)
    baseline = json.loads((study/(TASK+".baseline.json")).read_bytes())
    evaluations = [(baseline["evaluation"],baseline["evaluation_sha256"],"registered")]
    matrix = json.loads((study/"feedback_matrix.json").read_bytes())
    for row in matrix["rows"]:
        if row["task"] != TASK:
            continue
        campaign = json.loads(Path(row["campaign"]).read_bytes())
        for cid, candidate in campaign["candidates"].items():
            ref = candidate.get("evaluation")
            if cid != row["baseline"] and ref and candidate.get("valid"):
                evaluations.append((ref["path"],ref["sha256"],campaign["id"]))
    rows = []
    for name, checksum, origin in evaluations:
        evaluation = verified(name,checksum)
        cid = evaluation["source_candidate_id"]
        expected = evaluation["device_packages"][cid]
        folder = root/expected
        folder.mkdir(exist_ok=True)
        evidence = folder/"result.json"
        if not evidence.exists():
            package = next((p for p in CACHE.rglob(cid+".json") if digest(p)==expected),None)
            if package is None:
                raise ValueError("evaluation device package unavailable")
            with device_slot(wait_seconds=900) as slot:
                attempts = list(folder.glob("score-*"))
                work = folder/f"score-{len(attempts)+1}"
                command,bind = container(work, memory="4g")
                host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
                if host_mode:
                    package_arg = str(package)
                else:
                    bind(package,PACKAGES/package.name)
                    package_arg = str(PACKAGES/package.name)
                log = run_container(work,command,["-m","optimization.rounding_audit","--package",
                                                   package_arg],90,slot)
                lines = [line.partition("=")[2] for line in log.read_text().splitlines() if line.startswith("ROUNDING_RESULT=")]
                if len(lines) != 1:
                    raise ValueError("missing isolated rounding results")
                cases = json.loads(lines[0])
                if set(cases) != set(WITNESSES):
                    raise ValueError("missing rounding boundary")
                save(evidence,{"registration_sha256":digest(path),"candidate":cid,"package_sha256":expected,
                               "cases":cases,"passed":all(r["passed"] for r in cases.values())})
        result = json.loads(evidence.read_bytes())
        if (result["registration_sha256"] != digest(path) or result["candidate"] != cid
                or result["package_sha256"] != expected):
            raise ValueError("rounding result is bound to a different compiled source")
        rows.append({"origin":origin,"evaluation_sha256":checksum,**result,"report":str(evidence),"sha256":digest(evidence)})
    save(root/"results.json",{"task":TASK,"registration_sha256":digest(path),"rows":rows})
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--package",type=Path)
    target.add_argument("--study",type=Path)
    args = cli.parse_args()
    if args.package is not None:
        check_device(args.package)
    else:
        from optimization.jobs import device_slot
        with device_slot(args.study/".rounding-audit.lock"):
            print([(r["origin"],r["passed"]) for r in audit(args.study.resolve())],flush=True)
