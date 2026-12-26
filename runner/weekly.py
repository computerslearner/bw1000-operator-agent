"""Shared saved-input, checking and reporting path for registered weekly tasks."""
import hashlib
import math
import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from runner.contract import ROOT, hash_files
from optimization.shape_registry import load_shape_spec, shape_set_digest, task_shapes
from optimization.v2_contract import contract_manifest, reduce_probe, softmax_probe


@dataclass(frozen=True)
class WeeklyTask:
    key: str
    task_id: str
    input_names: tuple
    dimensions: tuple
    dcu_shapes: tuple
    atol: float
    rtol: float
    row_output: bool = False
    spec_version: str = "weekly-v2.0"
    numeric_profile: str = "F32-v1"
    input_dtype: str = "float32"
    output_dtype: str = "float32"
    precision_description: str = "float32"

    @property
    def directory(self):
        return ROOT / "tasks" / self.key

    @property
    def reference(self):
        return importlib.import_module("tasks." + self.key + ".reference")

    def shape_key(self, row):
        shape = tuple(row[axis] for axis in self.dimensions)
        return shape if len(shape) > 1 else shape[0]

    def output_shape(self, inputs):
        shape_function = getattr(self.reference, "output_shape", None) if "K" in self.dimensions else None
        if shape_function is not None:
            return shape_function(inputs)
        return (inputs[0].shape[0], 1) if self.row_output else inputs[0].shape


def v2_lifecycle(task, shape_spec):
    spec = load_shape_spec(shape_spec)
    shapes = task_shapes(task.key, spec=spec)
    shape = next((row for row in shapes if row["shape_id"] == "S01"), shapes[0])
    return {**shape, **dict(zip(shape["axes"], shape["values"])), "seed": 2026,
            "pattern": "uniform", "case_id": shape["shape_id"] + "-lifecycle"}


def performance_shapes(rows):
    seen = set()
    result = []
    for row in rows:
        if row.get("pattern") != "uniform" or row.get("shape_id") in seen:
            continue
        seen.add(row["shape_id"])
        result.append({key: value for key, value in row.items() if key not in ("seed", "pattern", "case_id")})
    return result


def load_contract(task, scope="dcu", *, engineering=None, shape_spec=None):
    if scope not in ("dcu", "all"):
        raise ValueError("scope must be dcu or all")
    if shape_spec is not None:
        if scope != "all":
            raise ValueError("v2 shape specifications require full development coverage")
        spec = load_shape_spec(shape_spec)
        manifest = contract_manifest(task.key, spec=spec)
        policy = json.loads((task.directory / "eval_config.json").read_text(encoding="utf-8"))
        tolerance = json.loads((task.directory / "tolerance_record.json").read_text(encoding="utf-8"))
        policy["tolerance"] = tolerance
        policy["shape_set_version"] = spec["spec_version"]
        policy["shape_set_sha256"] = shape_set_digest(spec)
        rows = list(manifest["rows"])
        rows.extend(manifest["specials"])
        return rows, policy
    manifest = json.loads((task.directory / "cases.json").read_text(encoding="utf-8"))
    policy = json.loads((task.directory / "eval_config.json").read_text(encoding="utf-8"))
    tolerance = json.loads((task.directory / "tolerance_record.json").read_text(encoding="utf-8"))
    if (manifest["spec_version"], manifest["task_id"], manifest["numeric_profile"]) != (
            task.spec_version, task.task_id, task.numeric_profile):
        raise ValueError("unexpected task identity")
    if (tolerance["state"], tolerance["atol"], tolerance["rtol"]) != (
            "provisional", task.atol, task.rtol):
        raise ValueError("only the registered provisional tolerance is supported")
    policy["tolerance"] = tolerance
    if engineering is not None:
        if scope != "all":
            raise ValueError("engineering shapes require full development coverage")
        from runner.engineering import shapes
        manifest["shapes"] = shapes(task, engineering)
    allowed = set(task.dcu_shapes) if scope == "dcu" else {s["shape_id"] for s in manifest["shapes"]}
    rows = []
    for shape in manifest["shapes"]:
        if shape["shape_id"] in allowed:
            for seed in manifest["seeds"]:
                rows.append({**shape, "seed": seed, "pattern": "uniform",
                             "case_id": f'{shape["shape_id"]}-uniform-s{seed}'})
    rows.extend(manifest["specials"])
    if engineering is not None:
        from runner.engineering import regression_rows
        rows.extend(regression_rows(task, engineering))
    return rows, policy


def tensor_hash(*inputs):
    digest = hashlib.sha256()
    for tensor in inputs:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare_inputs(task, rows, directory, *, shape_spec=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    generator_hash = hashlib.sha256((task.directory / "reference.py").read_bytes()).hexdigest()
    shape_binding = None
    if shape_spec is not None:
        spec = load_shape_spec(shape_spec)
        shape_binding = {"version": spec["spec_version"], "sha256": shape_set_digest(spec)}
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "spec_version": task.spec_version, "task_id": task.task_id, "numeric_profile": task.numeric_profile,
        "torch": torch.__version__, "generator_sha256": generator_hash, "cases": {},
        "shape_spec": shape_binding}
    if manifest["generator_sha256"] != generator_hash or manifest["task_id"] != task.task_id:
        raise ValueError("input generator or task changed; register a distinct dataset version")
    if manifest.get("shape_spec") != shape_binding:
        raise ValueError("saved input manifest belongs to another shape specification")
    for row in rows:
        file = directory / (row["case_id"] + ".pt")
        record = manifest["cases"].get(row["case_id"])
        if record is None:
            if file.exists():
                raise ValueError("unregistered input file already exists")
            if row.get("input_transform") == "negate_first":
                inputs = task.reference.make_inputs({**row, "pattern": "uniform"})
                inputs[0].neg_()
            elif (shape_spec is not None and task.key == "reduce_sum_v1"
                  and row["pattern"] in {"row_tags", "cancel_tail", "ones"}):
                inputs = reduce_probe(row)
            elif shape_spec is not None and task.key == "softmax_v1" and row["pattern"] == "alternating_peak":
                inputs = softmax_probe(row)
            else:
                inputs = task.reference.make_inputs(row)
            with file.open("xb") as stream:
                torch.save(dict(zip(task.input_names, inputs)), stream)
            manifest["cases"][row["case_id"]] = {**row, "file": str(file),
                "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "input_sha256": tensor_hash(*inputs)}
        else:
            if any(record.get(k) != v for k, v in row.items()):
                raise ValueError("saved case definition differs from the contract")
            if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != record["file_sha256"]:
                raise ValueError("saved input bytes changed")
            payload = torch.load(file, map_location="cpu", weights_only=True)
            inputs = tuple(payload[name] for name in task.input_names)
            task.reference.validate_inputs(*inputs)
            if tensor_hash(*inputs) != record["input_sha256"]:
                raise ValueError("saved input values changed")
    if path.is_file() and json.loads(path.read_bytes()) == manifest:
        return manifest
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)
    return manifest


def development_inputs(task, rows, *, engineering=None, shape_spec=None):
    lifecycle = v2_lifecycle(task, shape_spec) if shape_spec is not None else json.loads((task.directory / "cases.json").read_text(encoding="utf-8"))["lifecycle"]
    input_rows = rows if any(r["case_id"] == lifecycle["case_id"] for r in rows) else rows + [lifecycle]
    suffix = ""
    if shape_spec is not None:
        suffix = "-" + shape_set_digest(load_shape_spec(shape_spec))[:16]
        if task.key in {"reduce_sum_v1", "softmax_v1"}:
            from runner.task_registry import get_task_adapter
            suffix += "-" + get_task_adapter(task.key).contract_hash(shape_spec)[:16]
    dataset = ROOT / "results/inputs" / f"{task.spec_version}-{task.task_id.lower()}-{task.numeric_profile.lower()}{suffix}"
    if engineering is not None:
        dataset = ROOT / "results/inputs" / ("engineering-" + task.key + "-" + engineering["sha256"][:16])
    manifest = prepare_inputs(task, input_rows, dataset, shape_spec=shape_spec)
    inputs = {"manifest": str(dataset / "manifest.json"),
                        "manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
                        "generator_torch": manifest["torch"], "generator_sha256": manifest["generator_sha256"],
                        "cases": {r["case_id"]: {**manifest["cases"][r["case_id"]],
                                                 "file": str(dataset / (r["case_id"] + ".pt"))}
                                  for r in input_rows}}
    return lifecycle, input_rows, inputs


def bytes_equal(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def inspect_output(inputs, old_inputs, output, expected, *, atol, rtol):
    if not bool(torch.isfinite(expected).all()):
        return {"status": "reference_error", "reason": "reference_nonfinite"}
    reason = None
    if not isinstance(output, torch.Tensor):
        reason = "output_type"
    elif output.shape != expected.shape:
        reason = "shape"
    elif output.dtype != expected.dtype:
        reason = "dtype"
    elif output.device != expected.device:
        reason = "device"
    elif not output.is_contiguous():
        reason = "noncontiguous_output"
    elif any(output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in inputs):
        reason = "output_aliases_input"
    elif any(not bytes_equal(x, old) for x, old in zip(inputs, old_inputs)):
        reason = "input_modified"
    if reason:
        return {"status": "interface_fail", "reason": reason}
    if not bool(torch.isfinite(output).all()):
        return {"status": "numeric_fail", "reason": "nonfinite_output"}
    delta = (output - expected).abs()
    worst = int(delta.argmax().item())
    bad = int((delta > atol + rtol * expected.abs()).sum().item())
    remainder, position = worst, []
    for size in reversed(expected.shape):
        position.append(remainder % size)
        remainder //= size
    result = {"status": "provisional_pass" if bad == 0 else "numeric_fail",
              "max_abs_error": float(delta.flatten()[worst].item()), "bad_element_count": bad,
              "worst_index": worst, "worst_position": list(reversed(position)),
              "reference_at_worst": float(expected.flatten()[worst].item()),
              "candidate_at_worst": float(output.flatten()[worst].item())}
    if bad:
        from runner.numeric_diagnostics import point
        mask=(delta > atol + rtol * expected.abs()).flatten()
        first=int(mask.nonzero()[0].item());rem=first;pos=[]
        for size in reversed(expected.shape):pos.append(rem%size);rem//=size
        result['first_violation']={'index':first,'position':list(reversed(pos)),
            'reference':float(expected.flatten()[first].item()),'candidate':float(output.flatten()[first].item()),
            'absolute_error':float(delta.flatten()[first].item()),
            'threshold':float((atol+rtol*expected.abs()).flatten()[first].item()),
            'atol':atol,'rtol':rtol,'arithmetic':'same tensor dtype and criterion as original check',
            'reference_bits':point(expected,first),'candidate_bits':point(output,first)}
    if bad == 0:
        torch.testing.assert_close(output, expected, atol=atol, rtol=rtol,
                                   equal_nan=False, check_dtype=True, check_device=True)
    return result


def native_check(task, function, inputs, atol, rtol, *, lifecycle=False):
    original = tuple(x.detach().cpu().clone() for x in inputs)
    actual = tuple(x.clone() for x in inputs)
    def once():
        before = tuple(x.detach().cpu().clone() for x in actual)
        expected = task.reference.reference(*(x.clone() for x in actual)).detach().cpu().clone()
        output = function(*actual)
        torch.cuda.synchronize()
        if not isinstance(output,torch.Tensor) or output.device != actual[0].device:
            return {"status":"interface_fail","reason":"device_or_type"}, None
        if not output.is_contiguous() or any(output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in actual):
            return {"status":"interface_fail","reason":"alias_or_layout"}, None
        after = tuple(x.detach().cpu() for x in actual)
        from runner.numeric_diagnostics import enrich
        result=inspect_output(after,before,output.detach().cpu(),expected,atol=atol,rtol=rtol)
        return enrich(task,actual,result),output
    try:
        check,first = once()
        if not lifecycle or check["status"] != "provisional_pass":
            return check
        saved = first.detach().cpu().clone()
        actual[0].mul_(0.5)
        for value in actual[1:]:
            value.neg_()
        check,_ = once()
        if not bytes_equal(first.detach().cpu(),saved):
            return {"status":"interface_fail","reason":"old_output_overwritten"}
        return {**check,"same_input_addresses":True,"old_output_unchanged":True}
    finally:
        for tensor,copy in zip(inputs,original):
            if not bytes_equal(tensor.detach().cpu(),copy):
                raise ValueError("candidate modified protected input storage")


def check_residual_rounding(function, device):
    # A single nonzero lane makes the reduction order irrelevant.
    x = torch.zeros((1,128),dtype=torch.float16,device=device)
    residual = torch.zeros_like(x)
    gamma = torch.ones(128,dtype=x.dtype,device=device)
    x[0,0] = 0.001556396484375
    residual[0,0] = 0.0024890899658203125
    expected = 1.2705078125
    actual = function(x,residual,gamma)[0,0].item()
    return {"passed":actual==expected,"observed":actual if math.isfinite(actual) else None,
            "expected":expected,"case":"single_active_lane_fp16_residual_v1"}


def softmax_row_check(output):
    # Separate dev invariant. Sum rounded FP16 probabilities in FP32.
    import math
    error = (output.float().sum(dim=-1) - 1).abs()
    maximum = error.max().item()
    negative = bool((output < 0).any())
    limit = torch.finfo(torch.float16).eps
    return {"passed": not negative and maximum <= limit, "rows": output.shape[0],
            "max_row_error": maximum if math.isfinite(maximum) else None,
            "limit": limit, "negative": negative}


def check_call(task, function, inputs, *, atol, rtol):
    result = check_regular_call(task,function,inputs,atol=atol,rtol=rtol)
    if (result["status"]=="provisional_pass" and getattr(task,"key",None)=="residual_rmsnorm_v1"
            and tuple(inputs[0].shape)==(1,128)):
        try:
            witness = check_residual_rounding(function,inputs[0].device)
        except Exception as error:
            return {"status":"runtime_fail","reason":"residual_rounding_probe","error":str(error)}
        result["residual_rounding"] = witness
        if not witness["passed"]:
            result.update(status="numeric_fail",reason="residual_intermediate_rounding")
    return result


def check_regular_call(task, function, inputs, *, atol, rtol):
    task.reference.validate_inputs(*inputs)
    from runner.device_package import PACKAGES
    if PACKAGES.is_dir():
        return native_check(task,function,inputs,atol,rtol)
    actual_inputs = tuple(x.clone() for x in inputs)
    expected = task.reference.reference(*(x.clone() for x in inputs))
    try:
        output = function(*actual_inputs)
        if inputs[0].device.type != "cpu":
            torch.cuda.synchronize()
        from runner.numeric_diagnostics import enrich
        return enrich(task,actual_inputs,inspect_output(actual_inputs, inputs, output, expected, atol=atol, rtol=rtol))
    except Exception as exc:
        return {"status": "runtime_fail", "reason": type(exc).__name__, "error": str(exc)}


def check_lifecycle(task, function, inputs, *, atol, rtol):
    from runner.device_package import PACKAGES
    if PACKAGES.is_dir():
        task.reference.validate_inputs(*inputs)
        return native_check(task,function,inputs,atol,rtol,lifecycle=True)
    actual_inputs = tuple(x.clone() for x in inputs)
    task.reference.validate_inputs(*actual_inputs)
    try:
        expected = task.reference.reference(*(x.clone() for x in actual_inputs))
        first = function(*actual_inputs)
        initial = inspect_output(actual_inputs, inputs, first, expected, atol=atol, rtol=rtol)
        if initial["status"] != "provisional_pass":
            return initial
        saved_first = first.clone()
        actual_inputs[0].mul_(0.5)
        for value in actual_inputs[1:]:
            value.neg_()
        before = tuple(x.clone() for x in actual_inputs)
        second_expected = task.reference.reference(*(x.clone() for x in actual_inputs))
        second = function(*actual_inputs)
        if inputs[0].device.type != "cpu":
            torch.cuda.synchronize()
        checked = inspect_output(actual_inputs, before, second, second_expected, atol=atol, rtol=rtol)
        if not bytes_equal(first, saved_first):
            return {"status": "interface_fail", "reason": "old_output_overwritten"}
        return {**checked, "same_input_addresses": True, "old_output_unchanged": True}
    except Exception as exc:
        return {"status": "runtime_fail", "reason": type(exc).__name__, "error": str(exc)}


def write_coverage(directory, result):
    import csv
    rows = result.get("coverage")
    if not rows:
        return
    path = directory / "coverage.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "failure_reasons": json.dumps(row["failure_reasons"])} for row in rows)
    result["coverage_csv"] = str(path)


def current_toolchain():
    import ctypes
    import subprocess
    data = {"dtk_path": str(Path("/opt/dtk").resolve())}
    queries = {"hipcc_version": ["/opt/dtk/bin/hipcc", "--version"],
               "tilelang_git_commit": ["git", "-C", str(ROOT / "third_party/tilelang-hygon"),
                                      "rev-parse", "HEAD"]}
    for name, command in queries.items():
        try:
            data[name] = subprocess.check_output(command, text=True, timeout=10).strip()
        except Exception as exc:
            data[name], data[name + "_reason"] = None, repr(exc)
    for name, api in (("hip_driver_version_raw", "hipDriverGetVersion"),
                      ("hip_runtime_version_raw", "hipRuntimeGetVersion")):
        try:
            lib = ctypes.CDLL("/opt/dtk/hip/lib/libamdhip64.so")
            function = getattr(lib, api)
            function.argtypes = [ctypes.POINTER(ctypes.c_int)]
            value = ctypes.c_int()
            if function(ctypes.byref(value)) != 0:
                raise RuntimeError(api + " failed")
            data[name] = value.value
        except Exception as exc:
            data[name], data[name + "_reason"] = None, repr(exc)
    return data


def make_timed_calls(task, kernels, row, inputs, *, poison_output=False):
    """Resolve registry metadata before sampling; both calls allocate their normal output."""
    reference_function = task.reference.reference
    compiled = kernels[task.shape_key(row)]
    shape, device = task.output_shape(inputs), inputs[0].device
    def candidate():
        output = torch.empty(shape, dtype=getattr(torch, getattr(task, "output_dtype", "float32")), device=device)
        compiled(*inputs, output)
        return output
    def checked():
        output = torch.full(shape, float("nan"), dtype=getattr(torch, getattr(task, "output_dtype", "float32")), device=device)
        compiled(*inputs, output)
        return output
    return lambda: reference_function(*inputs), checked if poison_output else candidate


@torch.inference_mode()
def run_request(task, request_path):
    import csv
    import time
    import traceback
    from importlib.metadata import version
    from runner.compiler import build_shapes, evaluation_source
    from runner.device import verify_assigned_device
    from runner.timing import benchmark_weekly_pair
    from runner.worker import save

    request_path = Path(request_path)
    directory = request_path.parent
    request = json.loads(request_path.read_text(encoding="utf-8"))
    result_path = directory / "worker_result.json"
    def shape_progress(phase, shape, **fields):
        event = {"unix": time.time(), "phase": phase, "shape": shape, **fields}
        with (directory / "shape-events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        save(directory / "shape-progress.json", event)

    result = {"schema_version": "1.1", "status": "running", "stage": "device", "task_id": task.task_id,
              "spec_version": task.spec_version, "numeric_profile": task.numeric_profile,
              "task_key": task.key, "scope_selection": request["scope"],
              "compile": {"status": "not_run"}, "correctness": {"status": "not_run"},
              "timing": {"status": "not_run"}}
    started = time.perf_counter()
    save(result_path, result)
    try:
        result["device"] = verify_assigned_device()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        shape_spec = request.get("shape_spec")
        rows, policy = load_contract(task, request["scope"], engineering=request.get("engineering_context"), shape_spec=shape_spec)
        if request.get("engineering_context") is not None:
            result["engineering_context"] = request["engineering_context"]
        if shape_spec is not None:
            result["shape_spec"] = shape_spec
            result["shape_set_version"] = policy.get("shape_set_version")
            result["shape_set_sha256"] = policy.get("shape_set_sha256")
        result["tolerance_record"] = policy["tolerance"]
        result["tolerance_state"] = policy["tolerance"]["state"]
        result["timing_protocol_id"] = policy["timing_protocol_id"]
        source, source_root = evaluation_source(request, directory)
        from runner.task_registry import get_task_adapter
        if get_task_adapter(task.key).contract_hash(shape_spec) != request["task_hash"]:
            raise ValueError("task contract changed after submission")
        if hash_files([ROOT / "env/environment.json", ROOT / "env/packages.txt", ROOT / "env/activate.sh"]) != request["environment_id"]:
            raise ValueError("environment changed after submission")
        if hashlib.sha256((ROOT / policy["spec_path"]).read_bytes()).hexdigest() != policy["spec_sha256"]:
            raise ValueError("specification bytes changed")
        recorded = json.loads((ROOT / "env/environment.json").read_text(encoding="utf-8"))
        result["runtime"] = {name: version(name) for name in ("torch", "tilelang", "apache-tvm-ffi")}
        if (result["runtime"]["torch"] != recorded["torch"]["distribution_version"] or
                result["runtime"]["tilelang"] != recorded["tilelang"]["version"]):
            raise RuntimeError("installed versions differ from the recorded environment")
        result["environment_record"] = recorded
        result["environment_current"] = current_toolchain()
        result["precision_settings"] = {
            "torch_version": torch.__version__, "hip_version": torch.version.hip,
            "input_output_accumulation": task.precision_description, "autograd": False,
            "tf32": None, "tf32_reason": "HIP worker; no TF32 mode was applied",
            "target": "hcu", "mcpu": torch.cuda.get_device_properties(0).gcnArchName.split(":")[0],
            "compile_options": "tilelang.compile target=hcu, mcpu=device architecture; source snapshot is authoritative",
            "additional_compile_flags": None, "additional_compile_flags_reason": "no explicit flags supplied by this candidate",
            "spec_sha256": policy["spec_sha256"]}
        result["stage"] = "inputs"
        lifecycle, input_rows, result["inputs"] = development_inputs(task, rows, engineering=request.get("engineering_context"), shape_spec=shape_spec)
        result["stage"] = "compile"
        started = time.perf_counter()
        save(result_path, result)
        kernels, builds = build_shapes(source, [task.shape_key(r) for r in input_rows], request["plan"], directory / "generated", source_root=source_root, progress=shape_progress)
        result["compile"] = {"status": "passed", "seconds": time.perf_counter() - started,
                             "shapes": builds, "cache_policy": "disabled", "cache_hit": False}

        def load(row):
            item = result["inputs"]["cases"][row["case_id"]]
            payload = torch.load(item["file"], map_location="cpu", weights_only=True)
            inputs = tuple(payload[name] for name in task.input_names)
            if tensor_hash(*inputs) != item["input_sha256"]:
                raise ValueError("input values changed before device copy")
            return tuple(value.to("cuda") for value in inputs)

        def invoke(row, *inputs, poison=False):
            output = torch.empty(task.output_shape(inputs), dtype=getattr(torch, task.output_dtype), device=inputs[0].device)
            if poison:
                output.fill_(float("nan"))
            key = task.shape_key(row)
            kernels[key](*inputs, output)
            return output

        result["stage"] = "correctness"
        started = time.perf_counter()
        tolerance = {key: policy["tolerance"][key] for key in ("atol", "rtol")}
        checks = []
        for row in rows:
            inputs = load(row)
            row_check = {}
            def checked_invoke(*values):
                output = invoke(row, *values, poison=True)
                if (shape_spec is not None and task.key == "softmax_v1"
                        and isinstance(output, torch.Tensor) and output.shape == values[0].shape
                        and output.dtype == values[0].dtype and output.device == values[0].device):
                    row_check.update(softmax_row_check(output))
                return output
            checked = check_call(task, checked_invoke, inputs, **tolerance)
            if row_check:
                checked["softmax_rows"] = row_check
                if not row_check["passed"] and checked["status"] == "provisional_pass":
                    checked.update(status="numeric_fail", reason="softmax_probability_invariant")
            checks.append({**row, **checked, "tolerance_version": policy["tolerance"]["version"]})
        inputs = load(lifecycle)
        life = check_lifecycle(task, lambda *values: invoke(lifecycle, *values), inputs, **tolerance)
        checks.append({**lifecycle, "case_id": lifecycle["shape_id"] + "-lifecycle", "pattern": "lifecycle",
                       **life, "tolerance_version": policy["tolerance"]["version"]})
        passed = all(c["status"] == "provisional_pass" for c in checks)
        result["correctness"] = {"status": "provisional_pass" if passed else "failed",
                                 "cases": checks, "seconds": time.perf_counter() - started}
        from runner.engineering import shapes
        all_shapes = performance_shapes(rows) if shape_spec is not None else shapes(task, request.get("engineering_context"))
        result["coverage"] = []
        for shape in all_shapes:
            related = [c for c in checks if c["shape_id"] == shape["shape_id"]]
            ordinary = [c for c in related if c["pattern"] == "uniform"]
            status = ("provisional_pass" if len(ordinary) == 2 and
                      all(c["status"] == "provisional_pass" for c in related) else
                      "not_run" if not ordinary else "failed")
            result["coverage"].append({**shape, "correctness_status": status,
                "ordinary_cases": len(ordinary), "case_count": len(related),
                "tolerance_state": "provisional", "timing_status": "not_run",
                "speedup": None, "task_id": task.task_id, "numeric_profile": task.numeric_profile,
                "spec_version": task.spec_version, "candidate_id": request["candidate_id"],
                "device_id": result["device"]["pci_bus_id"],
                "failure_reasons": [c.get("reason", c["status"]) for c in related if c["status"] != "provisional_pass"],
                "report": str(directory / "report.json")})
        save(result_path, result)
        if not passed:
            failures = [c["status"] for c in checks if c["status"] != "provisional_pass"]
            result.update(status=("interface_fail" if "interface_fail" in failures else
                                  "reference_error" if "reference_error" in failures else
                                  "runtime_fail" if "runtime_fail" in failures else "numeric_fail"))
            write_coverage(directory, result)
            save(result_path, result)
            return 2
        if request["check_only"]:
            result["timing"] = {"status": "not_run", "reason": "check_only"}
        else:
            result["stage"] = "timing"
            started = time.perf_counter()
            save(result_path, result)
            measured = []
            fields = ("run_id task_id numeric_profile shape_id seed device_id candidate_id implementation metric "
                      "round_id sample_id inner_repeats elapsed_us spec_version timing_protocol_id "
                      "tolerance_version group_total_us").split()
            with (directory / "raw_timing.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    if row["pattern"] != "uniform" or row["seed"] != 2026:
                        continue
                    inputs = load(row)
                    reference_call, candidate_call = make_timed_calls(task, kernels, row, inputs)
                    shape = task.shape_key(row)
                    shape_progress("timing_start", shape, shape_id=row["shape_id"])
                    def timing_progress(phase, **fields):
                        shape_progress(phase, shape, shape_id=row["shape_id"], **fields)
                    data = benchmark_weekly_pair(reference_call, candidate_call, progress=timing_progress)
                    shape_progress("timing_end", shape, shape_id=row["shape_id"])
                    metadata = {"run_id": request["run_id"], "task_id": task.task_id, "numeric_profile": task.numeric_profile,
                        "shape_id": row["shape_id"], "seed": 2026, "device_id": result["device"]["pci_bus_id"],
                        "candidate_id": request["candidate_id"], "spec_version": task.spec_version,
                        "timing_protocol_id": policy["timing_protocol_id"],
                        "tolerance_version": policy["tolerance"]["version"]}
                    writer.writerows({**metadata, **sample} for sample in data["samples"])
                    measured.append({**row, "shape": [row[axis] for axis in task.dimensions], **data})
                    coverage = next(c for c in result["coverage"] if c["shape_id"] == row["shape_id"])
                    coverage.update(timing_status="diagnostic_measured", speedup=data["wall_speedup"])
            result["timing"] = {"status": "diagnostic_measured", "seconds": time.perf_counter()-started,
                                 "shapes": measured, "csv": str(directory / "raw_timing.csv")}
        result.update(status="provisional_pass", stage="complete")
        write_coverage(directory, result)
        save(result_path, result)
        return 0
    except Exception as exc:
        stage = result["stage"]
        result.update(status={"compile":"compile_fail", "timing":"timing_failed"}.get(stage,"platform_error"),
                      error=repr(exc))
        if stage in ("compile", "correctness", "timing"):
            result[stage].update(status="failed",seconds=time.perf_counter()-started)
        traceback.print_exc()
        write_coverage(directory, result)
        save(result_path, result)
        return 1
