"""Load and build a candidate only inside the evaluation worker."""
import base64
import hashlib
import json
import struct
import re
import subprocess
import importlib.util
import sys
from types import ModuleType
import time
import uuid
from pathlib import Path


def evaluation_source(request, directory):
    source = Path(request["source"])
    candidate_id = request.get("source_candidate_id")
    if candidate_id is None:
        source = source.resolve()
        if (source.parent != directory
                or hashlib.sha256(source.read_bytes()).hexdigest() != request["source_hash"]):
            raise ValueError("candidate snapshot changed")
        return source, None
    from optimization.candidates import valid_digest, verify_bundle

    manifest_digest = request.get("source_manifest_sha256")
    if not valid_digest(manifest_digest):
        raise ValueError("missing or invalid candidate manifest hash")
    bundle = directory / "source_bundle"
    candidate = verify_bundle(bundle, candidate_id=candidate_id,
                              task_key=request["task_key"], task_hash=request["task_hash"],
                              manifest_sha256=manifest_digest)
    root = bundle / "source"
    entry_name = candidate.manifest["entry"]
    if source != root / entry_name or request["source_hash"] != candidate.manifest["files"][entry_name]:
        raise ValueError("candidate entry does not match the source bundle")
    return source, root


def load_candidate(path, *, source_root=None):
    name = "candidate_" + uuid.uuid4().hex
    if source_root is not None:
        package = ModuleType(name)
        package.__path__ = [str(source_root)]
        sys.modules[name] = package
        parts = Path(path).relative_to(source_root).with_suffix("").parts
        return check_candidate_module(importlib.import_module(".".join((name, *parts))))

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("candidate must be an importable Python source file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return check_candidate_module(module)


def check_candidate_module(module):
    if not callable(getattr(module, "build", None)):
        raise ValueError("candidate must define build for the registered task")
    return module


def _executable_digest(image):
    """Fingerprint executable sections of a little-endian ELF64 separately from labels."""
    if len(image) < 64 or image[:6] != b"\x7fELF\x02\x01":
        return None
    offset = struct.unpack_from("<Q", image, 40)[0]
    size, count = struct.unpack_from("<HH", image, 58)
    if size < 64 or not count or offset + size * count > len(image):
        return None
    sections = []
    for i in range(count):
        p = offset + i * size
        flags, _, start, length = struct.unpack_from("<QQQQ", image, p + 8)
        if flags & 4 and length:
            if start + length > len(image):
                return None
            sections.append(length.to_bytes(8, "little") + image[start:start+length])
    return hashlib.sha256(b"".join(sections)).hexdigest() if sections else None


def _metadata(image, symbol, *, reader="/opt/dtk/llvm/bin/llvm-readobj"):
    """Resource declarations from the launched image. Never infer dynamic utilization."""
    if image[:6] != b"\x7fELF\x02\x01" or not Path(reader).is_file():
        return None
    try:
        proc = subprocess.run([reader, "--notes", "-"], input=image, capture_output=True,
                              timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    notes = proc.stdout.decode("utf8", errors="replace")
    if "gfx936" not in notes or re.findall(r"\.name:\s+(\S+)", notes) != [symbol]:
        return None
    result = {}
    for key in ("vgpr_count", "sgpr_count", "sgpr_spill_count", "vgpr_spill_count",
                "private_segment_fixed_size", "group_segment_fixed_size", "wavefront_size",
                "max_flat_workgroup_size", "fp64_status"):
        matches = re.findall(r"\." + key + r":\s+(\d+)", notes)
        if len(matches) == 1:
            result[key] = int(matches[0])
    return result or None


def graph_record(graph):
    """Evidence only. No binary contents or tensors are embedded in the report."""
    images = [base64.b64decode(item, validate=True) for item in graph["binaries"]]
    elf = [hashlib.sha256(image).hexdigest() for image in images]
    executable = [_executable_digest(image) for image in images]
    doc = {"calls": graph["calls"], "workspace": graph["workspace"], "elf_sha256": elf}
    def digest(data):
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Never infer equal execution from a missing text section. Retain the full binary digest.
    activity = {"calls": [{k: v for k, v in c.items() if k != "symbol"} for c in graph["calls"]],
                "workspace": graph["workspace"], "code": executable if all(executable) else elf}
    static = (_metadata(images[0], graph["calls"][0]["symbol"])
              if len(images) == len(graph["calls"]) == 1 else None)
    return {**doc, "graph_sha256": digest(doc), "text_sha256": executable, "resources": static,
            "code_and_launch_sha256": digest(activity)}


def build_shapes(source, shapes, plan, directory, *, source_root=None, progress=None):
    from runner.device_package import PACKAGES, load_graphs
    if PACKAGES.is_dir():
        return load_graphs(source_root, shapes, plan, progress=progress)
    module = load_candidate(source, source_root=source_root)
    kernels, records = {}, []
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for n in sorted(set(shapes)):
        if progress:
            progress("compile_start", n)
        start = time.perf_counter()
        kernel = module.build(*n, **plan) if isinstance(n, tuple) else module.build(n, **plan)
        elapsed = time.perf_counter() - start
        if not callable(kernel):
            raise ValueError("build must return a callable kernel")
        label = "_".join(map(str, n)) if isinstance(n, tuple) else str(n)
        generated = directory / f"kernel_{label}.hip"
        if callable(getattr(kernel, "get_kernel_source", None)):
            # Keep the compiler input byte-for-byte identical on Windows and Linux.
            generated.write_bytes(kernel.get_kernel_source().encode("utf-8"))
        kernels[n] = kernel
        dimensions = {"shape": list(n)} if isinstance(n, tuple) else {"N": n}
        backend = getattr(kernel, "__hcu_launch_backend__", None)
        if isinstance(backend, str) and backend in ("prepared", "ctypes"):
            dimensions["launch_backend"] = backend
            graph = getattr(kernel, "__hcu_device_graph__", None)
            if isinstance(graph, dict) and graph.get("binaries") and graph.get("calls"):
                dimensions["device_graph"] = graph_record(graph)
        if progress:
            progress("compile_end", n, seconds=elapsed)
        records.append({**dimensions, "status": "passed", "seconds": elapsed,
                        "generated_source": str(generated) if generated.exists() else None})
    return kernels, records
