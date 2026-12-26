"""Isolated direct use of the delivered Python callable, supplementary to device-only scoring."""
import argparse,json,time,os
from pathlib import Path

def kernel_only_guard():
 """Allow allocation/metadata in the SDK adapter; disallow host arithmetic."""
 import torch
 from torch.utils._python_dispatch import TorchDispatchMode
 class OnlyKernelAndAllocation(TorchDispatchMode):
  def __torch_dispatch__(self,func,types,args=(),kwargs=None):
   if func not in (torch.ops.aten.empty_like.default,torch.ops.aten.empty.memory_format,torch.ops.aten.as_strided.default):
    raise ValueError('candidate callable used a host tensor operation: '+str(func))
   return func(*args,**(kwargs or {}))
 return OnlyKernelAndAllocation()

def validate(source,package,task_key,block,threads):
 import torch
 from torch.utils._python_dispatch import TorchDispatchMode
 from runner.compiler import load_candidate
 from runner.task_registry import get_task_adapter
 from runner.device import verify_assigned_device
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 task=get_task_adapter(task_key).task;data=json.loads(package.read_bytes());rows=[];compiles=[];torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 from optimization import rounding_audit
 rounding={}
 module=load_candidate(source,source_root=source.parent)
 for key,case in data['cases'].items():
  shape=case['shape'];start=time.perf_counter();kernel=module.build(*shape,block=block,threads=threads);compiled=time.perf_counter()-start;count={'calls':0}
  if not callable(kernel):raise ValueError('source build did not return callable')
  out_indices=getattr(kernel,'out_idx',None)
  if out_indices not in (None,[]):raise ValueError('autoallocated out_idx violates caller-owned output ABI')
  def call(*inputs):
   out=torch.full(task.output_shape(inputs),float('nan'),dtype=getattr(torch,task.output_dtype),device=inputs[0].device)
   with kernel_only_guard():kernel(*inputs,out)
   torch.cuda.synchronize();count['calls']+=1;return out
  if task_key == rounding_audit.TASK and key == rounding_audit.SHAPE:
   def direct_rounding(a, b, bias, out):
    with kernel_only_guard():
     kernel(a, b, bias, out)
   rounding = rounding_audit.check_outputs(direct_rounding)
  for seed in [1237,1291]:
   cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':seed});values=tuple(t.to('cuda') for t in cpu)
   checked=check_call(task,call,values,atol=task.atol,rtol=task.rtol);life=check_lifecycle(task,call,values,atol=task.atol,rtol=task.rtol);rows.append({'shape':shape,'seed':seed,'input_hash':tensor_hash(*cpu),'check':checked,'lifecycle':life,'actual_source_calls_cumulative':count['calls']})
  compiles.append({'shape':shape,'seconds':compiled,'out_idx':out_indices,'returned_callable':True})
 return {'task':task_key,'device':verify_assigned_device(),'rows':rows,'compiles':compiles,'rounding':rounding,'passed':bool(rows) and all(r['passed'] for r in rounding.values()) and all(r['check']['status']=='provisional_pass' and r['lifecycle']['status']=='provisional_pass' for r in rows),'execution':'original generated module.build and original returned callable with real GPU tensors and caller output; not the export proxy','host_tensor_computation':'blocked during candidate callable; only empty allocations and SDK as_strided metadata views permitted','performance_gate':False}
def verify_observations(observed, extra, package):
    """Compare the direct-call run with the independently scored inputs."""
    if observed.get("device", {}).get("pci_bus_id") != extra["device"]["pci_bus_id"]:
        raise ValueError("direct callable used a different device")
    expected = {(tuple(row["shape"]), row["seed"]): row["input_hash"] for row in extra["rows"]}
    rows = observed["rows"]
    actual = {(tuple(row["shape"]), row["seed"]): row["input_hash"] for row in rows}
    if not expected or len(rows) != len(expected) or actual != expected:
        raise ValueError("direct callable input coverage differs from device scoring")
    shapes = {tuple(case["shape"]) for case in package["cases"].values()}
    compiled = observed["compiles"]
    if len(compiled) != len(shapes) or {tuple(row["shape"]) for row in compiled} != shapes:
        raise ValueError("direct callable compilation coverage differs from its package")
    if any(row["returned_callable"] is not True or row["out_idx"] not in (None, []) for row in compiled):
        raise ValueError("direct callable output ABI differs from the contract")
    passed = all(row["check"]["status"] == "provisional_pass" and
                 row["lifecycle"]["status"] == "provisional_pass" for row in rows)
    if observed.get("task") == "matmul_bias_silu_v1":
        from optimization.rounding_audit import WITNESSES
        witnesses = observed.get("rounding", {})
        if set(witnesses) != set(WITNESSES):
            raise ValueError("incomplete direct callable rounding coverage")
        for name, row in witnesses.items():
            expected_value, omitted_value = WITNESSES[name][-2:]
            if (row["expected"], row["omit_named_rounding"]) != (expected_value, omitted_value):
                raise ValueError("rounding witness differs from the registered reference")
            differences = row.get("different_elements")
            if type(differences) is not int or differences < 0:
                raise ValueError("invalid rounding witness difference count")
            if "observed" not in row:
                raise ValueError("missing rounding witness observation")
            actual = row["observed"]
            if actual is not None and type(actual) not in (int, float):
                raise ValueError("invalid rounding witness observation")
            if differences == 0 and actual != expected_value:
                raise ValueError("rounding witness observation differs from its passing reference")
            if type(row["passed"]) is not bool or row["passed"] != (differences == 0):
                raise ValueError("rounding witness status disagrees with its output")
            passed = passed and row["passed"]
    if observed["passed"] is not passed:
        raise ValueError("direct callable summary disagrees with individual rows")
    return passed


def original_call(work, state, candidate, package, slot):
    from optimization.device_worker import container, run_container
    from runner.contract import ROOT
    from runner.device_package import PACKAGES

    command, bind = container(work, memory="4g")
    for name in ("agent", "tasks/task_catalog.json", "tasks/" + state["task"]):
        bind(ROOT / name, ROOT / name)
    host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
    if host_mode:
        source_arg = str(candidate.directory / "source" / candidate.manifest["entry"])
        package_arg = str(package)
    else:
        bind(candidate.directory / "source", "/candidate")
        bind(package, PACKAGES / package.name)
        source_arg = "/candidate/" + candidate.manifest["entry"]
        package_arg = str(PACKAGES / package.name)
    log = run_container(work, command, [
        "-m", "agent.generation_abi_validation", "--source", source_arg,
        "--task", state["task"], "--package", package_arg,
        "--block", str(state["plan"]["block"]), "--threads", str(state["plan"]["threads"])
    ], 600, slot)
    return log, source_observations(log, state["task"])


def source_observations(log, task):
    prefix = "SOURCE_ABI_RESULT="
    replies = [line[len(prefix):] for line in log.read_text().splitlines() if line.startswith(prefix)]
    if len(replies) != 1:
        raise ValueError("expected one direct callable report")
    observed = json.loads(replies[0])
    if observed["task"] != task:
        raise ValueError("direct callable task differs from the source run")
    return observed


def verify_source(run_id):
    from agent import generation
    from agent.generation_evidence import checked, read, ref, require_delivery
    from optimization.candidates import CandidateStore
    from optimization.jobs import device_slot
    from runner.contract import ROOT, report_run_id
    from runner.process import save

    run_id = report_run_id(run_id)
    folder = generation.RUNS / run_id
    if not (folder / "generation.json").is_file():
        raise ValueError("unknown source generation run")
    with device_slot(folder / ".generation.lock"):
        state = read(folder / "generation.json")
        if state["status"] != "provisional_pass" or state["origin"] not in ("model", "replay"):
            raise ValueError("source verification requires a validated model or replay run")
        validation = require_delivery(state, independent=state["origin"] == "model")
        candidate = CandidateStore().load(state["candidate"])
        package = checked(validation["references"]["package"])
        extra = read(checked(validation["references"]["extra"]))
        work = ROOT / "reports" / "source-verifications" / run_id / report_run_id()
        work.mkdir(parents=True, exist_ok=False)
        summary = {"run_id": run_id, "origin": state["origin"], "candidate": candidate.id,
                   "source_hashes": candidate.manifest["files"], "plan": state["plan"],
                   "validation": state["independent_validation"], "package": ref(package),
                   "pci": validation["pci"], "report": str(work / "report.json")}
        try:
            with device_slot(wait_seconds=240) as slot:
                log, observed = original_call(work, state, candidate, package, slot)
            passed = verify_observations(observed, extra, read(package))
            summary.update(status="provisional_pass" if passed else "correctness_fail",
                           passed=passed, shapes=len(observed["compiles"]), cases=len(observed["rows"]), log=ref(log))
            save(work / "report.json", {**summary, "observed": observed})
        except Exception as exc:
            summary.update(status="verification_error", passed=False, error=str(exc))
            if (work / "process.log").is_file():
                summary["log"] = ref(work / "process.log")
            save(work / "report.json", summary)
        return summary


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--block',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args();print('SOURCE_ABI_RESULT='+json.dumps(validate(a.source,a.package,a.task,a.block,a.threads)),flush=True)
