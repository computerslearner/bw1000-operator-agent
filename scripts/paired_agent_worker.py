"""Fresh-process worker for paired_agent_pilot. Only compiles frozen local templates."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import torch
import tilelang

from runner.device import verify_assigned_device
from runner.process import save
from runner.weekly import load_contract, check_call, check_lifecycle, make_timed_calls, tensor_hash
from runner.timing import benchmark_weekly_pair
from tasks.layernorm_compat_v1.reference import TASK as LN
from tasks.matmul_v1.reference import TASK as MM
from tasks.reduce_sum_v1.reference import TASK as RS

ORIGINAL = "3a365e6030316e9179e2b4f70ab1b620cddd0ad22ecb9b653d0284dec58e3927"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def module(folder, name, text):
    path = folder / (name + ".py")
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def compile_plan(task, key, shape, folder):
    if task == RS:
        assert not os.environ.get("HLK_ELEMENTWISE_REDUCE_LIBRARY")
        code = Path("kernels/hcu/reduce_sum_fp16.py").read_text()
        return module(folder, key, code).build(*shape)
    if task == LN:
        source = Path("original_ln.py").read_bytes()
        assert sha(source) == ORIGINAL
        code = source.decode()
        mode, threads = key.split("_")
        if mode != "reload":
            assert shape == (512, 4096)
            prefix, body = code.split("    def layernorm_fp16(")
            if mode in ("both", "cache"):
                read = 'x = T.Cast("float32", X[bx, idx])'
                assert body.count(read) == 3
                a, b, c, d = body.split(read)
                body = a + read + b + "x = sum_tile[i, j]" + c + "x = sum_tile[i, j]" + d
            if mode in ("both", "parallel"):
                assert body.count("T.serial(tile)") == 1
                body = body.replace("T.serial(tile)", "T.Parallel(tile)")
            code = prefix + "    def layernorm_fp16(" + body
        obj = module(folder, key, code)
        return obj.build(*shape, threads=int(threads))

    code = Path("kernels/hcu/matmul_fp16.py").read_text()
    if key.startswith("scalar_"):
        return module(folder, key, code)._scalar_parent(*shape, threads=int(key.split("_")[1]))
    tile = tuple(map(int, key.split("_")[1:]))
    assert shape == (1024, 1024, 1024) and all(x % t == 0 for x, t in zip(shape, tile))
    assert not os.environ.get("HLK_MATRIX_FP16_LIBRARY")
    code = code.replace("tile = _mmac_tiles(m,n,k)", f"tile = {tile}")
    return module(folder, key, code).build(*shape)


def validate(task, key, rows, folder):
    shape = task.shape_key(rows[0])
    kernel = compile_plan(task, key, shape, folder)
    hip = kernel.get_kernel_source()
    (folder / (key + ".hip")).write_text(hip)
    entry = {
        "shape": shape,
        "hip": sha(hip.encode()),
        "source": sha((folder / (key + ".py")).read_bytes()),
        "checks": [],
        "passed": False,
    }
    save(folder / (key + ".json"), entry)

    def call(*xs):
        y = torch.full(
            task.output_shape(xs), float("nan"), dtype=getattr(torch, task.output_dtype), device="cuda"
        )
        kernel(*xs, y)
        return y

    examples = [(row["case_id"], task.reference.make_inputs(row)) for row in rows]
    if task != RS and shape in [(512, 4096), (1024, 1024, 1024)]:
        for kind in ["zeros", "tail_probe"]:
            examples.append((kind, task.reference.make_inputs(dict(rows[0], pattern=kind))))
        if task == LN:
            _, g, b = examples[0][1]
            x = torch.ones(shape, dtype=torch.float16)
            examples.append(("constant", (x.clone(), g, b)))
            x[:, ::2] += 2**-10
            examples.append(("near_constant", (x, g, b)))
    for i, (case, cpu) in enumerate(examples):
        data = tuple(t.cuda() for t in cpu)
        for fn in [check_call, check_lifecycle] if not i else [check_call]:
            result = fn(task, call, data, atol=task.atol, rtol=task.rtol)
            entry["checks"].append(dict(case=case, checker=fn.__name__, inputs=tensor_hash(*cpu), **result))
            if result["status"] != "provisional_pass":
                save(folder / (key + ".json"), entry)
                raise ValueError(f"{key} {case} {result['status']}")
    entry["passed"] = True
    save(folder / (key + ".json"), entry)
    return kernel


@torch.inference_mode()
def main(folder):
    os.sched_setaffinity(0, {16})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    device = verify_assigned_device()
    save(
        folder / "runtime.json",
        dict(
            device=device,
            pid=os.getpid(),
            timestamp=time.time(),
            torch=torch.__version__,
            hip=torch.version.hip,
            tilelang=tilelang.__version__,
            arch=torch.cuda.get_device_properties(0).gcnArchName,
        ),
    )
    job = json.loads((folder.parent / "job.json").read_bytes())
    for task, ident, base in [(LN, "D04", "reload_128"), (MM, "D08", "scalar_128")]:
        rows, policy = load_contract(task, "all")
        assert (task.atol, task.rtol) == tuple(policy["tolerance"][k] for k in ("atol", "rtol"))
        targets = [r for r in rows if r["shape_id"] == ident]
        if job["full"]:
            for sid in sorted(set(r["shape_id"] for r in rows) - {ident}):
                sub = folder / (task.key + "-" + sid)
                sub.mkdir()
                validate(task, base, [r for r in rows if r["shape_id"] == sid], sub)
        pairs = [p for p in job["pairs"] if (p[1].startswith(("mmac_", "scalar_"))) == (task == MM)]
        if not pairs:
            continue
        row = next(r for r in targets if r["seed"] == 2026)
        xs = tuple(x.cuda() for x in task.reference.make_inputs(row))
        calls = {}
        for key in sorted(set(x for pair in pairs for x in pair) - {"torch"}):
            try:
                k = validate(task, key, targets, folder)
                calls["torch"], calls[key] = make_timed_calls(task, {task.shape_key(row): k}, row, xs)
            except Exception as exc:
                print("REJECT", key, str(exc)[:240], flush=True)
                save(folder / (key + ".failure.json"), {"error": repr(exc)[:3000]})
        torch.cuda.synchronize()
        for a, b in pairs[::-1] if folder.name == "w1" else pairs:
            if a not in calls or b not in calls:
                continue
            prefix = folder / (a + "--" + b)
            if folder.name == "w0":
                for i in range(2):
                    save(Path(f"{prefix}.aa{i}.json"), benchmark_weekly_pair(calls[a], calls[a]))
            data = benchmark_weekly_pair(calls[a], calls[b])
            save(prefix.with_suffix(".json"), data)
            print(folder.name, a, b, round(data["wall_speedup"], 5), flush=True)
    if job.get("regression"):
        for task, ident, plan in [
            (LN, "D01", "reload_128"),
            (MM, "D01", "scalar_128"),
            (RS, "D01", "reduce"),
            (RS, "D04", "reduce"),
        ]:
            sub = folder / (task.key + "-" + ident)
            sub.mkdir()
            rows = [r for r in load_contract(task, "all")[0] if r["shape_id"] == ident]
            k = validate(task, plan, rows, sub)
            row = rows[0]
            xs = tuple(x.cuda() for x in task.reference.make_inputs(row))
            calls = make_timed_calls(task, {task.shape_key(row): k}, row, xs)
            save(sub / "timing.json", benchmark_weekly_pair(*calls))
    save(folder / "done.json", {"time": time.time()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
