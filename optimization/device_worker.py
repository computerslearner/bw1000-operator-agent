"""Compile candidate Python in a disposable container, score its device package separately."""
import hashlib
import json
from functools import lru_cache
import re
import subprocess
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.isolation import IMAGE, ENTRYPOINT, container_base
from runner.contract import ROOT, evaluation_task
from runner.environment import pci_load_window
from runner.device_package import PACKAGES, checked_graph
from runner.observation import digest, evaluation_report, observation_task
from runner.process import run_command, save

BOOT = ENTRYPOINT.split("exec python")[0] + 'export TILELANG_DISABLE_CACHE=1\nexec python "$@"'
RUNTIME = ("runner","env","runtime",".venv","third_party","optimization")
CACHE = ROOT/"results/source_optimization/device_packages"

def run_container(work, command, arguments, seconds, slot):
    cid = work / "container.cid"
    log = work/"process.log"
    try:
        process = run_command([*command,"--entrypoint","/usr/bin/bash",IMAGE,"-c",BOOT,"worker",*arguments],
                              log,timeout_seconds=seconds,output_limit_bytes=32*1024**2,pass_fds=(slot,))
        save(work/"process.json",process)
    finally:
        if cid.is_file():
            ident = cid.read_text().strip()
            if re.fullmatch("[0-9a-f]{64}",ident):
                subprocess.run(["docker","rm","-f",ident],capture_output=True,timeout=20)
    if process["status"] != "passed" or process["returncode"] != 0:
        raise RuntimeError(f"container {process['status']}, exit {process['returncode']}: {log}")
    return log

def container(work, *, memory="2g"):
    work.mkdir(parents=True,exist_ok=True)
    command,bind = container_base(work, memory=memory)
    for name in RUNTIME:
        bind(ROOT/name,ROOT/name)
    return command,bind

def geometry(baseline):
    task, _ = observation_task(baseline,full=True)
    return input_geometry(task, baseline["inputs"])


def input_geometry(task, inputs_record):
    import torch
    cases = {}
    # Specials and lifecycle may have shapes absent from performance rows.
    for row in inputs_record["cases"].values():
        dims = [row[a] for a in task.dimensions]
        key = "x".join(map(str,dims))
        if key in cases:
            continue
        source = Path(row["file"]).resolve()
        if not source.is_relative_to(ROOT/"results/inputs") or digest(source) != row["file_sha256"]:
            raise ValueError("input geometry must come from the bound development dataset")
        data = torch.load(source,map_location="cpu",weights_only=True)
        inputs = [data[name] for name in task.input_names]
        io = [[list(t.shape),str(t.dtype).split(".")[-1]] for t in inputs]
        io.append([list(task.output_shape(inputs)),task.output_dtype])
        cases[key] = {"key":key,"shape":dims,"io":io}
    return cases

@lru_cache(maxsize=16)
def _binary_hash(path, size, changed_ns):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def package_key(candidate, plan, cases, runtime):
    binding = {"manifest": candidate.manifest_sha256, "entry": candidate.manifest["entry"],
               "plan": plan, "cases": cases, "runtime": runtime}
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compile_package(work, candidate, baseline, seconds, slot, *, cases=None, cache_root=None):
    from runner.weekly import current_toolchain
    import torch
    signature = digest(Path(__file__).with_name("device_export.py"))
    cases = geometry(baseline) if cases is None else {k: dict(v) for k, v in cases.items()}
    libs = ROOT / "third_party/tilelang-hygon/build/lib"
    binaries = {}
    for binary in (libs/"libtilelang.so", libs/"libtvm_compiler.so", Path("/opt/dtk/llvm/bin/clang")):
        stat = binary.stat()
        binaries[binary.name] = _binary_hash(binary, stat.st_size, stat.st_ctime_ns)
    runtime = {"exporter":signature, "compiler_loader":digest(ROOT/"runner/compiler.py"), "image":IMAGE,
               "boot":BOOT, "toolchain":current_toolchain(), "binaries":binaries,
               "torch":str(torch.__version__), "hip":torch.version.hip,
               "arch":torch.cuda.get_device_properties(0).gcnArchName, "flags":baseline["plan"]}
    identity = package_key(candidate,baseline["plan"],cases,runtime)
    dest = (CACHE if cache_root is None else Path(cache_root)) / identity / (candidate.id+".json")
    receipt = dest.with_suffix(".sha256")
    if receipt.exists():
        if digest(dest) != receipt.read_text():
            raise ValueError("compiled device package changed")
        return dest
    command,bind = container(work)
    request = work/"request.json"
    save(request,{"entry":candidate.manifest["entry"],"plan":baseline["plan"],"cases":list(cases.values())})
    bind(request,"/request.json")
    bind(candidate.directory/"source","/candidate")
    log = run_container(work,command,["-m","optimization.device_export","/request.json"],seconds,slot)
    lines = [line.partition(b"=")[2] for line in log.read_bytes().splitlines() if line.startswith(b"HCU_DEVICE_PACKAGE=")]
    if len(lines) != 1:
        raise ValueError("compiler did not return exactly one device package")
    try:
        graphs = json.loads(lines[0])
        if set(graphs) != set(cases):
            raise ValueError("compiled shape set differs from contract")
        for key,row in cases.items():
            checked_graph(graphs[key],len(row["io"]))
            row["graph"] = graphs[key]
    except (TypeError, KeyError, IndexError, RecursionError) as error:
        raise ValueError("invalid device package structure") from error
    dest.parent.mkdir(parents=True,exist_ok=True)
    save(dest,{"manifest":candidate.manifest_sha256,"plan":baseline["plan"],"exporter":signature,"image":IMAGE,"cases":cases})
    receipt.write_text(digest(dest))
    return dest

def score(work,module,args,run_id,packages,baseline,seconds,slot,*,cpu_affinity=None):
    kind = {"runner.evaluate":"evaluations","runner.compare":"comparisons","runner.profile":"profiles"}[module]
    scorer_memory = "4g"
    command,bind = container(work, memory=scorer_memory)
    if cpu_affinity is not None:
        import os
        if (not isinstance(cpu_affinity,list) or not cpu_affinity
                or any(type(cpu) is not int or cpu not in os.sched_getaffinity(0) for cpu in cpu_affinity)):
            raise ValueError("scoring CPUs outside the available CPU set")
        command.extend(["--cpuset-cpus",",".join(map(str,sorted(set(cpu_affinity))))])
    for name in ("agent","schemas","tasks/task_catalog.json","tasks/"+baseline["task_key"]):
        bind(ROOT/name,ROOT/name)
    for pkg in set(packages):
        bind(pkg,PACKAGES/pkg.name)
        candidate = CandidateStore().load(pkg.stem)
        bind(candidate.directory,candidate.directory)
    _,policy,_,_ = evaluation_task(baseline["task_key"],"all")
    spec = ROOT/policy["spec_path"]
    if not spec.is_relative_to(ROOT/"tasks"):
        bind(spec,spec)
    dataset = Path(baseline["inputs"]["manifest"]).resolve().parent
    if dataset.parent != ROOT/"results/inputs":
        raise ValueError("unexpected development dataset")
    bind(dataset,dataset)
    for flag in ("--baseline-report","--candidate-report"):
        if flag in args:
            path,_,_ = evaluation_report(args[args.index(flag)+1])
            if flag == "--candidate-report" and "--baseline-report" in args and str(path) == args[args.index("--baseline-report")+1]:
                continue
            bind(path.parent,path.parent)
    out = work/"published"
    out.mkdir(exist_ok=True)
    bind(out,ROOT/"reports"/kind,readonly=False)
    arguments = ["-m",module,*args,"--run-id",run_id]
    before = pci_load_window(baseline["device"]["pci_bus_id"])
    file = "metadata.json" if kind=="profiles" else "report.json"
    try:
        run_container(work,command,arguments,seconds,slot)
    except RuntimeError:
        if not (out/run_id/file).is_file():
            raise
    source = out/run_id
    target = ROOT/"reports"/kind/run_id
    data = json.loads((source/file).read_bytes())
    if data.get("run_id") != run_id or data.get("status") == "running":
        raise ValueError("score report incomplete")
    data["host_load"] = {"before":before,"after":pci_load_window(baseline["device"]["pci_bus_id"])}
    data.update(execution_backend="isolated-device",device_packages={p.stem:digest(p) for p in packages},
                timing_backend="HIP module launch via ctypes",scoring_image=IMAGE,scorer_memory=scorer_memory)
    save(source/file,data)
    source.rename(target)
    return target/file,data
