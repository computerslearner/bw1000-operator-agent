"""Independent ReduceSum device-package checks, using public additional inputs."""
import sys
import hashlib
import json
from pathlib import Path


def worker(package_file, output):
    import torch
    if not __debug__:
        raise RuntimeError("quality worker needs assertions")
    from concurrent.futures import ThreadPoolExecutor
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph, prepare_launch, prepared_launch_binding
    import os
    binding = json.loads(os.environ.get("HLK_PREPARED_LAUNCH_BINDING", "null"))
    if binding is not None and binding != prepared_launch_binding():
        raise ValueError("quality launcher differs from the selected binding")
    torch.set_num_threads(1)
    device = verify_assigned_device()
    package = json.loads(Path(package_file).read_bytes())
    checks = []
    graphs = {}
    patterns = ["random_91001", "random_91002", "zeros", "positive_constant",
                "negative_constant", "first_only", "last_only", "alternating_cancel"]
    for key, case in package["cases"].items():
        graph = LaunchGraph(case["graph"], case["io"])
        graphs[key] = graph if binding is None else prepare_launch(graph)
        if binding is not None and graphs[key] is graph:
            raise ValueError("quality case did not use prepared launch")

    def check(key, pattern, stream_kind):
        torch.cuda.set_device(0)
        m, n = package["cases"][key]["io"][0][0]
        if pattern.startswith("random_"):
            generator = torch.Generator().manual_seed(int(pattern.split("_")[1]))
            source = (torch.rand((m, n), generator=generator) * 2 - 1).half()
        else:
            source = torch.full((m, n), 1 if pattern == "positive_constant" else -1,
                                dtype=torch.float16)
            if pattern == "zeros":
                source.zero_()
            elif pattern == "first_only":
                source.zero_()
                source[:, 0] = .75
            elif pattern == "last_only":
                source.zero_()
                source[:, -1] = -.75
            elif pattern == "alternating_cancel":
                source[:, ::2] = 1
                source[:, -1] = torch.arange(m) % 3 * .25
        fingerprint = hashlib.sha256(source.numpy().tobytes()).hexdigest()
        stream = torch.cuda.default_stream() if stream_kind == "default" else torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = source.cuda()
            y = torch.empty((m, 1), device=x.device, dtype=torch.float32)
            y.fill_(float("nan"))
            graphs[key](x, y)
        stream.synchronize()
        observed = y.cpu()
        expected = source.sum(-1, keepdim=True, dtype=torch.float32)
        gpu_ref = x.sum(-1, keepdim=True, dtype=torch.float32).cpu()
        exact = source.sum(-1, keepdim=True, dtype=torch.float64)
        def count_bad(actual, ref):
            return int((~torch.isclose(actual.to(ref.dtype), ref, atol=1e-5, rtol=1e-6)).sum())
        bad = count_bad(observed, expected)
        detail = {"cpu32_bad":bad, "gpu32_bad":count_bad(observed,gpu_ref),"fp64_bad":count_bad(observed,exact),
                  "gpu32_v_fp64_bad":count_bad(gpu_ref,exact),"cpu32_v_fp64_bad":count_bad(expected,exact)}
        if bad:
            i=int((~torch.isclose(observed,expected,atol=1e-5,rtol=1e-6)).nonzero()[0,0])
            detail["witness"]=[i, observed[i].item(),expected[i].item(),gpu_ref[i].item(),exact[i].item()]
        assert torch.isfinite(observed).all() and torch.equal(x.cpu(), source)
        saved = observed.clone()
        # Reuse the input address with changed data and retain the first output.
        with torch.cuda.stream(stream):
            x.mul_(.5)
            z = torch.empty((m, 1), device=x.device, dtype=torch.float32)
            z.fill_(float("nan"))
            graphs[key](x, z)
        stream.synchronize()
        bad2 = count_bad(z.cpu(), (source * .5).sum(-1, keepdim=True, dtype=torch.float32))
        detail["second_cpu32_bad"]=bad2
        detail["second_gpu32_bad"]=count_bad(z.cpu(), x.sum(-1,keepdim=True,dtype=torch.float32).cpu())
        assert torch.equal(y.cpu(), saved) and z.data_ptr() != y.data_ptr()
        assert torch.equal(x.cpu(), source * .5)
        assert torch.isfinite(z).all()
        return {
            "shape": key, "pattern": pattern, "stream": stream_kind, "input_sha256": fingerprint,
            "passed": not bad and not bad2, **detail, "dtype": str(observed.dtype),
            "max_abs_error": (observed.float()-expected.float()).abs().max().item(),
            "old_output_unchanged": True, "changed_input_reused": True,
        }

    for key in graphs:
        for pattern in patterns:
            for stream in ("default", "nondefault"):
                checks.append(check(key, pattern, stream))
                Path(output).with_suffix(".progress.json").write_text(
                    json.dumps({"completed": len(checks), "last": checks[-1]}))
    # Each worker thread establishes its own current device and nondefault stream.
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks.extend(pool.map(lambda key: check(key, "random_91001", "thread_nondefault"), graphs))
    Path(output).write_text(json.dumps({
        "passed": all(c["passed"] for c in checks), "device": device, "launch_binding": binding,
        "package_sha256": hashlib.sha256(Path(package_file).read_bytes()).hexdigest(),
        "checks": checks, "count": len(checks), "kernel_calls": 2 * len(checks),
    }, indent=2))


def validate_quality(data, package_hash, pci, shapes, *, holdout=False, launch_binding=None):
    """Reject incomplete, substituted or mismatched evidence before any timing."""
    patterns = ("random_91001", "random_91002", "zeros", "positive_constant",
                "negative_constant", "first_only", "last_only", "alternating_cancel")
    expected = {(key, p, stream) for key in shapes for p in patterns
                for stream in ("default", "nondefault")}
    expected.update((key, "random_91001", "thread_nondefault") for key in shapes)
    checks = data["checks"]
    actual = {(c["shape"], c["pattern"], c["stream"]) for c in checks}
    count = 102 if holdout else 170
    if (data.get("launch_binding") != launch_binding
            or len(expected) != count or actual != expected or len(checks) != count
            or data["count"] != count or data["kernel_calls"] != 2 * count
            or data["package_sha256"] != package_hash or data["device"]["pci_bus_id"] != pci):
        raise ValueError("quality evidence does not match package, PCI or cases")
    passed = all(c["passed"] is True and c["cpu32_bad"] == c["second_cpu32_bad"] == 0
                 and c["old_output_unchanged"] and c["changed_input_reused"] for c in checks)
    if data["passed"] is not passed:
        raise ValueError("inconsistent quality status")
    return passed


def verify_package(work, package, pci, slot, *, launch_binding=None):
    from optimization.device_worker import container, run_container
    from runner.contract import ROOT
    from runner.observation import digest
    from runner.process import save
    from optimization.isolation import IMAGE

    work = Path(work).resolve()
    out = work / "output"
    out.mkdir(parents=True)
    command, bind = container(work / "worker", memory="16g")
    command.extend(["--env", f"PYTHONPATH={ROOT}"])
    if launch_binding is not None:
        command.extend(["--env", "HLK_PREPARED_LAUNCH_BINDING=" + json.dumps(launch_binding)])
    bind(Path(__file__).resolve(), "/quality.py")
    bind(package, "/package.json")
    bind(out, "/output", readonly=False)
    run_container(work / "worker", command, ["/quality.py", "/package.json", "/output/result.json"], 240, slot)
    proof = out / "result.json"
    data = json.loads(proof.read_bytes())
    shapes = json.loads(package.read_bytes())["cases"]
    passed = validate_quality(data, digest(package), pci, shapes, launch_binding=launch_binding)
    result = {"passed": passed, "candidate": package.stem, "pci": pci, "image": IMAGE,
              "worker": digest(Path(__file__)), "launch_binding": launch_binding,
              "package": digest(package), "report": str(proof),
              "sha256": digest(proof), "failed": sum(not c["passed"] for c in data["checks"])}
    save(work / "quality.json", result)
    return result


if __name__ == "__main__":
    worker(*sys.argv[1:])
