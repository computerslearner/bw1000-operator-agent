"""Audit normalization development tolerances using the registered saved inputs."""
import argparse
import json
from pathlib import Path

import torch

from runner.contract import ROOT, report_run_id
from runner.observation import digest, evaluation_report, observation_task
from runner.process import save
from runner.weekly import tensor_hash


def errors(actual, expected, tolerance):
    delta = (actual.double()-expected.double()).abs()
    threshold = tolerance["atol"]+tolerance["rtol"]*expected.double().abs()
    return {"elements":actual.numel(),"different":int(torch.count_nonzero(delta)),
            "outside_tolerance":int(torch.count_nonzero(~torch.isfinite(delta) | (delta>threshold))),
            "max_abs":delta.max().item()}


def audit(report_path):
    path,report,checksum = evaluation_report(report_path)
    task,_ = observation_task(report,full=True)
    if task.key not in ("rmsnorm_v1","residual_rmsnorm_v1"):
        raise ValueError("expected a registered FP16 normalization report")
    tolerance = report["tolerance_record"]
    rows = []
    for cid,row in sorted(report["inputs"]["cases"].items()):
        source = Path(row["file"]).resolve()
        if not source.is_relative_to(ROOT/"results/inputs") or digest(source)!=row["file_sha256"]:
            raise ValueError("development input file changed")
        data = torch.load(source,map_location="cpu",weights_only=True)
        values = [data[name] for name in task.input_names]
        if tensor_hash(*values)!=row["input_sha256"]:
            raise ValueError("development tensor values changed")
        ref = task.reference.reference(*values)
        x = values[0].double()
        gamma = values[-1].double()
        def norm(u):
            inv = torch.rsqrt(torch.sum(u*u,dim=-1,keepdim=True)/u.shape[-1]+1e-5)
            return (u*inv*gamma).half()
        if task.key=="residual_rmsnorm_v1":
            x = x+values[1].double()
        oracle = norm(x.half().double())
        result = {"case_id":cid,"registered_reference_vs_oracle":errors(ref,oracle,tolerance)}
        if task.key=="residual_rmsnorm_v1":
            result["omitted_intermediate_rounding_vs_oracle"] = errors(norm(x),oracle,tolerance)
        rows.append(result)
    report_dir = ROOT/"results/source_optimization/numeric_audits"/report_run_id()
    report_dir.mkdir(parents=True)
    out = report_dir/"audit.json"
    save(out,{"scope":"development","task":task.key,"input_report":str(path),"input_report_sha256":checksum,
              "implementation_sha256":digest(__file__),"reference_sha256":digest(task.directory/"reference.py"),
              "device":"cpu","torch":torch.__version__,"tolerance":tolerance,"cases":rows})
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evaluation")
    args=cli.parse_args()
    torch.set_num_threads(1)
    print(audit(args.evaluation))
