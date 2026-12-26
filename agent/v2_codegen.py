"""Check v2 model sources on the isolated gfx936 compiler without attaching any HCU."""
import argparse
import json
from pathlib import Path

from agent import generation, reduce_codegen
from agent.source_scoring import bound, receipt
from optimization.candidates import CandidateStore
from optimization.device_worker import container, run_container
from optimization.jobs import device_slot
from optimization.shape_registry import task_shapes
from runner.contract import ROOT
from runner.device_package import checked_graph
from runner.process import save
from runner.task_registry import get_task_adapter


def geometry(adapter, spec):
    task = adapter.task
    rows, _ = adapter.load_contract("all", shape_spec=spec)
    cases = {}
    for shape in task_shapes(task.key):
        row = next(r for r in rows if r["shape_id"] == shape["shape_id"] and r["pattern"] == "uniform")
        dims = [row[k] for k in task.dimensions]
        if dims != shape["values"] or list(task.dimensions) != shape["axes"]:
            raise ValueError("registered axis order changed")
        inputs = task.reference.make_inputs(row)
        if not isinstance(inputs, (tuple, list)):
            inputs = (inputs,)
        io = [[list(t.shape), str(t.dtype).split(".")[-1]] for t in inputs]
        io.append([list(task.output_shape(inputs)), task.output_dtype])
        cases[shape["shape_id"]] = dict(key=shape["shape_id"], shape=dims, io=io)
    if len(cases) != 10:
        raise ValueError("incomplete geometry")
    return cases


def compile_only(root, task, start, *, mmac=False):
    read = generation.read
    state = read(generation.RUNS/start["run"]/"generation.json")
    if state["status"] != "awaiting_device":
        return
    if state["task"] != task or state["prepared_sha256"] != start["request"]["sha256"]:
        raise ValueError("generation mismatch")
    adapter = get_task_adapter(task)
    candidate = CandidateStore().load(state["candidate"], task_key=task, task_hash=adapter.contract_hash())
    if candidate.manifest_sha256 != state["manifest_sha256"]:
        raise ValueError("source mismatch")
    if mmac:
        from optimization.matrix_mmac import materialize
        candidate = materialize(CandidateStore(), candidate, task)
    work = root/("mmac-rule" if mmac else "offline")/task/candidate.id
    if work.exists():
        if (work/"result.json").exists():
            return
        work = work/"snapshot-target"
        if work.exists():
            return
    cases = geometry(adapter, bound(read(root/"plan.json")["shapes"]))
    with device_slot(wait_seconds=60) as slot:
        command, bind = container(work, memory="10g")
        reduce_codegen.offline_command(command)
        command.extend(["--env", f"PYTHONPATH={ROOT}"])
        request = work/"request.json"
        snapshot = bound(generation.read(root/"plan.json")["hardware"])
        arch = generation.read(snapshot)["hip_properties"]["arch"]
        save(request, dict(entry=candidate.manifest["entry"], cases=list(cases.values()),
                           plan=state["plan"], offline_arch=arch))
        bind(request, "/request.json")
        bind(candidate.directory/"source", "/candidate")
        bind(Path(reduce_codegen.__file__).resolve(), "/lower.py")
        log = run_container(work, command, ["/lower.py", "--worker"], 450, slot)
    record, = [json.loads(line[7:]) for line in log.read_bytes().splitlines() if line.startswith(b"STATIC=")]
    if set(record["graphs"]) != set(cases):
        raise ValueError("missing graphs")
    launches = {}
    for key, graph in record["graphs"].items():
        checked_graph(graph, len(cases[key]["io"]))
        launches[key] = len(graph["calls"])
    save(work/"result.json", dict(plan=receipt(root/"plan.json"), log=receipt(log), request=receipt(request),
                                 parent=state["candidate"], origin="rule" if mmac else "model",
                                 task=task, run=start["run"], candidate=candidate.id, launches=launches,
                                 compiler=receipt(Path(reduce_codegen.__file__).resolve()), offline_arch=arch,
                                 device_executed=False, formal_performance_eligible=False))
    print(task, len(launches), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mmac", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    failures = []
    for task, start in generation.read(root/"plan.json")["starts"].items():
        if args.mmac and not task.startswith("matmul"):
            continue
        try:
            compile_only(root, task, start, mmac=args.mmac)
        except Exception as error:
            print(task, type(error).__name__, str(error)[-300:], flush=True)
            failures.append(task)
    if failures:
        raise SystemExit("offline failures: "+", ".join(failures))
