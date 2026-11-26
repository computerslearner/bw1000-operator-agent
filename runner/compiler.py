"""Load and build a candidate only inside the evaluation worker."""
import importlib.util
import time
import uuid
from pathlib import Path


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("candidate_" + uuid.uuid4().hex, path)
    if spec is None or spec.loader is None:
        raise ValueError("candidate must be an importable Python source file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "build", None)):
        raise ValueError("candidate must define build(n, *, block, threads)")
    return module


def build_shapes(source, shapes, plan, directory):
    module = load_candidate(source)
    kernels, records = {}, []
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for n in sorted(set(shapes)):
        start = time.perf_counter()
        kernel = module.build(*n, **plan) if isinstance(n, tuple) else module.build(n, **plan)
        elapsed = time.perf_counter() - start
        if not callable(kernel):
            raise ValueError("build must return a callable kernel")
        label = "_".join(map(str, n)) if isinstance(n, tuple) else str(n)
        generated = directory / f"kernel_{label}.hip"
        if callable(getattr(kernel, "get_kernel_source", None)):
            generated.write_text(kernel.get_kernel_source())
        kernels[n] = kernel
        dimensions = {"shape": list(n)} if isinstance(n, tuple) else {"N": n}
        records.append({**dimensions, "status": "passed", "seconds": elapsed,
                        "generated_source": str(generated) if generated.exists() else None})
    return kernels, records
