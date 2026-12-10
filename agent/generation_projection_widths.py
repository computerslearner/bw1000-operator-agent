"""Recheck a delivered model source on independently frozen projection widths."""
from pathlib import Path

from agent import generation_projection as worker
from agent.generation_evidence import checked, read, ref
from optimization.candidates import CandidateStore
from runner.contract import ROOT, report_run_id
from runner.process import save
from runner.task_registry import get_task_adapter

SPEC = ROOT / "configs/matmul_bias_silu_width_checks_v1.json"

def inputs(option, task):
    allowed = (SPEC, SPEC.with_name("matmul_bias_silu_width_checks_v2.json"),
               SPEC.with_name("matmul_bias_silu_width_checks_v3.json"))
    if (task != worker.TASK or not isinstance(option, dict)
            or not any(str(p) == option.get("path") and p.is_file() and option == ref(p) for p in allowed)):
        raise ValueError("projection width suite differs from the configured task or digest")
    spec = read(checked(option))
    adapter = get_task_adapter(task).task
    if spec["reference"] != ref(adapter.directory/"reference.py") or spec["axes"] != list(adapter.dimensions):
        raise ValueError("projection reference or shape axes changed")
    if spec["tolerance"] != {"atol":adapter.atol,"rtol":adapter.rtol}:
        raise ValueError("projection tolerance changed")
    return spec

def replay(receipt, binding, spec):
    report = read(checked(receipt))
    if report["binding"] != binding:
        raise ValueError("projection widths belong to another source, device or configuration")
    observed = worker.observation(checked(report["log"]))
    if observed["pci"] != binding["pci"] or report["rows"] != observed["rows"]:
        raise ValueError("projection width observations differ from the device log")
    passed = worker.verdict(observed["rows"],spec)
    if report["passed"] is not passed:
        raise ValueError("projection width verdict changed")
    return passed

def checked_run(folder, state, option, previous=None, *, cached_only=False):
    spec = inputs(option,state["task"])
    contract = get_task_adapter(state["task"]).contract_descriptor()
    candidate = CandidateStore().load(state["candidate"],task_key=state["task"],task_hash=contract["task_hash"])
    if candidate.manifest_sha256 != state["manifest_sha256"]:
        raise ValueError("projection width manifest changed")
    binding = dict(id=state["id"],candidate=candidate.id,manifest=candidate.manifest_sha256,
                   source=candidate.manifest["files"],plan=state["plan"],pci=state["validation_pci"],
                   cases=option,worker=ref(Path(worker.__file__)))
    if previous is not None:
        return previous, replay(previous,binding,spec)
    if cached_only:
        raise ValueError("projection width receipt missing")
    from optimization.device_worker import container,run_container
    from optimization.jobs import device_slot
    from runner.device import assigned_pci_bus_id
    import json

    if folder.name != state["id"] or assigned_pci_bus_id() != binding["pci"]:
        raise ValueError("projection width run or device mismatch")
    directory = ROOT/"reports/source-shape-checks"/folder.name/report_run_id()
    cmd,bind = container(directory,memory="6g")
    for name in ("agent","tasks/task_catalog.json","tasks/"+worker.TASK):
        bind(ROOT/name,ROOT/name)
    bind(candidate.directory/"source","/candidate")
    bind(checked(option),"/projection.json")
    with device_slot(wait_seconds=900) as slot:
        log = run_container(directory,cmd,["-m","agent.generation_projection","--source",
            "/candidate/"+candidate.manifest["entry"],"--plan",json.dumps(state["plan"])],600,slot)
    observed = worker.observation(log)
    path = directory/"widths.json"
    save(path,dict(binding=binding,rows=observed["rows"],passed=worker.verdict(observed["rows"],spec),log=ref(log)))
    receipt=ref(path)
    return receipt,replay(receipt,binding,spec)
