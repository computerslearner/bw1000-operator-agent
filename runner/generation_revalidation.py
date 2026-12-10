"""Direct-call correctness replay of immutable generated sources; no model backend."""
import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

PREFIX = "GENERATION_REVALIDATION="
PASS = "provisional_pass"


def verdict(rows, cases):
    expected = {c["id"] for c in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("invalid frozen case identities")
    if len(rows) != len(cases) or {r["id"] for r in rows} != expected:
        return False
    return all(r.get("check", {}).get("status") == PASS
               and (not c["lifecycle"] or r.get("lifecycle", {}).get("status") == PASS)
               for r, c in zip(sorted(rows, key=lambda x: x["id"]),
                               sorted(cases, key=lambda x: x["id"])))


def cpu_inputs(task, case):
    if "boundary" in case:
        from agent.generation_boundaries import boundary_inputs
        return boundary_inputs(case["boundary"])
    if "witness" in case:
        from agent.generation_witnesses import make
        return make(task.key, case["shape"], case["witness"])
    if "one_hot" in case:
        import torch
        x = torch.zeros(case["shape"], dtype=getattr(torch, task.input_dtype))
        x[:, case["one_hot"]] = 1.
        return (x,)
    args = dict(zip(task.dimensions, case["shape"]), seed=case["seed"], pattern=case["pattern"])
    values = task.reference.make_inputs(args)
    if case.get("bias_override"):
        row = case["bias_override"]
        values[2][row["column"]] = row["value"]
    return values


def worker(spec, source, evidence):
    import torch
    from agent.generation_abi_validation import kernel_only_guard
    from runner.compiler import load_candidate
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    from runner.weekly import tensor_hash, inspect_output, current_toolchain
    from runner.numeric_diagnostics import enrich
    device = verify_assigned_device()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    task = get_task_adapter(spec["task"]).task
    assert hashlib.sha256(source.read_bytes()).hexdigest() == spec["source_sha256"]
    module = load_candidate(source, source_root=source.parent)
    rows, compiled = [], []
    evidence.mkdir(exist_ok=True)
    counts = {"calls": 0}
    guard_size, sentinel = 16, 3.25

    def event(kind, **data):
        print("REVALIDATION_EVENT=" + json.dumps(dict(kind=kind, unix=time.time(), **data)), flush=True)

    def make_values(cpu):
        values, stores = [], []
        for x in cpu:
            storage = torch.full((x.numel()+2*guard_size,), sentinel, dtype=x.dtype, device="cuda")
            value = storage[guard_size:-guard_size].view(x.shape)
            value.copy_(x)
            values.append(value)
            stores.append(storage)
        return tuple(values), stores

    def guard_ok(stores):
        return all(bool((v[:guard_size] == sentinel).all()) and
                   bool((v[-guard_size:] == sentinel).all()) for v in stores)

    with torch.inference_mode():
        for shape_index, shape in enumerate(spec["shapes"]):
            selected = [c for c in spec["cases"] if c["shape"] == shape]
            event("compile_start", shape=shape)
            started = time.monotonic()
            try:
                kernel = module.build(*shape, **spec["plan"])
                if not callable(kernel) or getattr(kernel, "out_idx", None) not in (None, []):
                    raise ValueError("callable must accept caller-owned output")
                get_source = getattr(kernel, "get_kernel_source", None)
                code = get_source() if callable(get_source) else None
                if isinstance(code, str):
                    (evidence / ("shape-"+str(shape_index)+".hip")).write_text(code)
                compiled.append(dict(shape=shape, status="compiled", seconds=time.monotonic()-started,
                                     hip_sha256=hashlib.sha256(code.encode()).hexdigest() if code else None))
                event("compile_end", shape=shape)
            except Exception as error:
                record = dict(status="compile_error", error=str(error), reason=type(error).__name__)
                compiled.append(dict(shape=shape, **record))
                for case in selected:
                    rows.append(dict(id=case["id"], shape=shape, input_sha256=case["input_sha256"], check=record))
                event("compile_error", shape=shape, error=str(error)[-1000:])
                continue

            def invoke(inputs):
                output_shape = task.output_shape(inputs)
                size = 1
                for d in output_shape:
                    size *= d
                storage = torch.full((size+2*guard_size,), sentinel, dtype=getattr(torch, task.output_dtype), device="cuda")
                out = storage[guard_size:-guard_size].view(output_shape)
                out.fill_(float("nan"))
                with kernel_only_guard():
                    kernel(*inputs, out)
                torch.cuda.synchronize()
                counts["calls"] += 1
                if not guard_ok([storage]):
                    raise ValueError("candidate wrote outside caller output")
                return out

            for case in selected:
                cpu = cpu_inputs(task, case)
                actual_hash = tensor_hash(*cpu)
                if actual_hash != case["input_sha256"]:
                    raise ValueError("frozen input bytes changed for " + case["id"])
                task.reference.validate_inputs(*cpu)
                row = dict(id=case["id"], shape=shape, input_sha256=actual_hash,
                           storage_offset_elements=guard_size, nondefault_stream=case["nondefault_stream"])
                stream = torch.cuda.Stream() if case["nondefault_stream"] else torch.cuda.current_stream()
                with torch.cuda.stream(stream):
                    values, stores = make_values(cpu)

                    def once(tolerance):
                        before = tuple(x.cpu().clone() for x in values)
                        expected = task.reference.reference(*(v.clone() for v in values)).cpu()
                        output = invoke(values)
                        result = inspect_output(tuple(v.cpu() for v in values), before, output.cpu(), expected, **tolerance)
                        if not guard_ok(stores):
                            result = dict(status="interface_fail", reason="input_guard_changed")
                        if result["status"] != PASS:
                            result = enrich(task, values, result)
                        return result, output

                    try:
                        row["check"], first = once(case["tolerance"])
                        if case["lifecycle"]:
                            saved = first.cpu().clone()
                            pointers = [v.data_ptr() for v in values]
                            values[0].mul_(0.5)
                            for value in values[1:]:
                                value.neg_()
                            row["lifecycle_input_sha256"] = tensor_hash(*values)
                            life, second = once(spec["tolerance"])
                            if not torch.equal(first.cpu().view(torch.uint8), saved.view(torch.uint8)):
                                life = dict(status="interface_fail", reason="old_output_overwritten")
                            elif first.data_ptr() == second.data_ptr():
                                life = dict(status="interface_fail", reason="output_storage_reused")
                            life.update(same_input_addresses=pointers == [v.data_ptr() for v in values],
                                        old_output_unchanged=bool(torch.equal(first.cpu().view(torch.uint8), saved.view(torch.uint8))),
                                        new_output_independent=first.data_ptr() != second.data_ptr())
                            row["lifecycle"] = life
                    except Exception as error:
                        row["check"] = dict(status="runtime_fail", reason=type(error).__name__, error=str(error))
                        row["traceback"] = traceback.format_exc()
                rows.append(row)
                event("case_end", case=case["id"], status=row["check"]["status"],
                      lifecycle=row.get("lifecycle", {}).get("status"))
    return dict(task=spec["task"], source_sha256=spec["source_sha256"], device=device,
                worker_pid=os.getpid(), rows=rows, compiled=compiled, counts=counts,
                passed=verdict(rows, spec["cases"]), toolchain=current_toolchain(),
                execution="original module.build and original callable, caller-allocated guarded output; no export proxy",
                model_calls=0, performance_gate=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.spec.read_bytes())
    print(PREFIX + json.dumps(worker(spec, a.source, a.evidence)), flush=True)


if __name__ == "__main__":
    main()
