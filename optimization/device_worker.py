"""Compile candidate Python in a disposable container, score its device package separately."""
import hashlib
import json
import os
from functools import lru_cache
import re
import subprocess
import sys
from pathlib import Path

from optimization.jobs import publish_report
from optimization.candidates import CandidateStore
from optimization.isolation import IMAGE, ENTRYPOINT, bind_runtime, container_base
from runner.contract import ROOT, evaluation_task
from runner.environment import pci_load_window
from runner.device_package import PACKAGES, checked_graph, prepared_launch_binding
from runner.observation import digest, evidence_path, evaluation_report, observation_task
from runner.process import run_command, save

BOOT = ENTRYPOINT.split('exec "$HLK_ROOT/.venv/bin/python"')[0] + 'export TILELANG_DISABLE_CACHE=1\nexec "$HLK_ROOT/.venv/bin/python" "$@"'
RUNTIME = ("runner","env","runtime",".venv","third_party","optimization")
CACHE = ROOT/"results/source_optimization/device_packages"

def run_container(work, command, arguments, seconds, slot, *, candidate_root=None):
    cid = work / "container.cid"
    log = work/"process.log"
    if os.environ.get("HLK_ISOLATION_MODE") == "host":
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if candidate_root is not None:
            env["HLK_CANDIDATE_ROOT"] = str(Path(candidate_root).resolve())
        process = run_command([sys.executable, *arguments], log,
                              timeout_seconds=seconds,
                              output_limit_bytes=32*1024**2,
                              env=env, pass_fds=(slot,))
        save(work/"process.json",process)
        if process["status"] != "passed" or process["returncode"] != 0:
            raise RuntimeError(f"host fallback {process['status']}, exit {process['returncode']}: {log}")
        return log
    try:
        process = run_command([*command,"--entrypoint","/bin/bash",IMAGE,"-c",BOOT,"worker",*arguments],
                              log,timeout_seconds=seconds,output_limit_bytes=32*1024**2,pass_fds=(slot,))
        save(work/"process.json",process)
    finally:
        if cid.is_file():
            ident = cid.read_text().strip()
            if re.fullmatch("[0-9a-f]{64}",ident):
                state = subprocess.run(["docker","inspect","--format","{{json .State}}",ident],capture_output=True,text=True,timeout=20)
                if state.returncode == 0:
                    save(work/"container-state.json",json.loads(state.stdout))
                subprocess.run(["docker","rm","-f",ident],capture_output=True,timeout=20)
    if process["status"] != "passed" or process["returncode"] != 0:
        raise RuntimeError(f"container {process['status']}, exit {process['returncode']}: {log}")
    return log

def container(work, *, memory="2g"):
    work.mkdir(parents=True,exist_ok=True)
    command,bind = container_base(work, memory=memory)
    command[:] = [argument for argument in command if argument != "--rm"]
    bind_runtime(bind, RUNTIME)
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
        source = evidence_path(row["file"]).resolve()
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


def compile_package(work, candidate, baseline, seconds, slot, *, cases=None, cache_root=None, trace_shapes=False):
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
    module = "optimization.compile_progress" if trace_shapes else "optimization.device_export"
    log = run_container(work,command,["-m",module,str(request)],seconds,slot,
                        candidate_root=candidate.directory/"source")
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

def verify_prepared_execution(kind, report, packages):
    if kind == "evaluations":
        rows = report["compile"]["shapes"]
    elif kind == "comparisons":
        rows = [r for group in report["compile"]["configurations"] for r in group["shapes"]]
    else:
        rows = report["worker"]["compile"]
    if not rows:
        raise ValueError("missing executed launch records")
    expected = {}
    for path in packages:
        cases = json.loads(path.read_bytes())["cases"]
        package_sha = digest(path)
        for key, case in cases.items():
            graph = case["graph"]
            fast = len(graph["calls"]) == 1 and not graph["workspace"]
            expected[package_sha, key] = "prepared" if fast else "ctypes"
    for row in rows:
        shape = row["shape"]
        key = "x".join(map(str, shape)) if isinstance(shape, list) else str(shape)
        if row.get("launch_backend") != expected[row["device_package_sha256"], key]:
            raise ValueError("observed launch backend differs from the bound scoring mode")


def scoring_memory(baseline):
    # Keep a prior trial's recorded cap for all its stages. Two large matrix
    # v2 trials exhausted the 4 GiB host cgroup during scoring and profiling.
    matrix = baseline.get("task_key") in ("matmul_v1", "matmul_bias_silu_v1")
    return baseline.get("scorer_memory", "16g" if matrix and baseline.get("shape_spec") else "4g")


def score(work,module,args,run_id,packages,baseline,seconds,slot,*,cpu_affinity=None,launch_binding=None):
    kind = {"runner.evaluate":"evaluations","runner.compare":"comparisons","runner.profile":"profiles"}[module]
    scorer_memory = scoring_memory(baseline)
    command,bind = container(work, memory=scorer_memory)
    inherited = baseline.get("launch_binding")
    if launch_binding is None:
        launch_binding = inherited
    elif module != "runner.evaluate" or (inherited is not None and inherited != launch_binding):
        raise ValueError("select a new launcher on a fresh baseline evaluation")
    if launch_binding is not None:
        if launch_binding != prepared_launch_binding():
            raise ValueError("installed launcher differs from the bound scoring backend")
        command.extend(["--env","HLK_PREPARED_LAUNCH_BINDING="+json.dumps(launch_binding)])

    if cpu_affinity is not None:
        import os
        if (not isinstance(cpu_affinity,list) or not cpu_affinity
                or any(type(cpu) is not int or cpu not in os.sched_getaffinity(0) for cpu in cpu_affinity)):
            raise ValueError("scoring CPUs outside the available CPU set")
        command.extend(["--cpuset-cpus",",".join(map(str,sorted(set(cpu_affinity))))])
    for name in ("agent","schemas","tasks/task_catalog.json","tasks/"+baseline["task_key"]):
        bind(ROOT/name,ROOT/name)
    if baseline.get("shape_spec") is not None:
        from runner.task_registry import get_task_adapter
        adapter = get_task_adapter(baseline["task_key"])
        shape_path = adapter._shape_spec_path(baseline["shape_spec"])
        if adapter.contract_hash(shape_path) != baseline["task_hash"]:
            raise ValueError("v2 scoring contract changed")
        bind(shape_path, shape_path)
    if baseline.get("engineering_context") is not None:
        from runner.engineering import dependencies
        from runner.task_registry import get_task_adapter
        for path in dependencies(get_task_adapter(baseline["task_key"]).task, baseline["engineering_context"]):
            bind(path, path)
    for pkg in set(packages):
        bind(pkg,PACKAGES/pkg.name)
        candidate = CandidateStore().load(pkg.stem)
        bind(candidate.directory,candidate.directory)
    _,policy,_,_ = evaluation_task(baseline["task_key"],"all")
    spec = ROOT/policy["spec_path"]
    if not spec.is_relative_to(ROOT/"tasks"):
        bind(spec,spec)
    dataset = evidence_path(baseline["inputs"]["manifest"]).resolve().parent
    if dataset.parent != ROOT/"results/inputs":
        raise ValueError("unexpected development dataset")
    bind(dataset,dataset)
    for flag in ("--baseline-report","--candidate-report"):
        if flag in args:
            path,_,_ = evaluation_report(args[args.index(flag)+1])
            if flag == "--candidate-report" and "--baseline-report" in args and str(path) == args[args.index("--baseline-report")+1]:
                continue
            if json.loads(path.read_bytes()).get("launch_binding") != launch_binding:
                raise ValueError("evaluation and scoring launcher differ")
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
                timing_backend="HIP module launch via ctypes",scoring_image=IMAGE,
                isolation_mode=("host-fallback" if os.environ.get("HLK_ISOLATION_MODE") == "host" else "container"),
                scorer_memory=scorer_memory)
    if launch_binding is not None:
        if data["status"] in ("provisional_pass", "diagnostic_measured", "captured"):
            verify_prepared_execution(kind, data, packages)
        data.update(launch_binding=launch_binding, timing_backend=launch_binding["backend"])
    save(source/file,data)
    publish_report(source,target)
    return target/file,data
