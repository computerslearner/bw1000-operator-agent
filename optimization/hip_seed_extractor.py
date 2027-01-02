"""Frozen 2b1d4ef G0 seed extraction and BW1000 ABI contract construction."""
from __future__ import annotations

import base64
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimization.hip_multishape import (
    ABIContract,
    MultiShapePortfolio,
    TensorArgSpec,
    load_hip_regime_config,
)
from runner.contract import ROOT
from runner.task_registry import get_task_adapter

DEFAULT_FREEZE_ARCHIVE = (
    ROOT
    / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/acceptance-evidence.tar.gz"
)
EXPECTED_ARCHIVE_SHA256 = "eac50e931c5af129c885900c01c02a5aa720a9e9074da14e0cf6adb4fb48f87d"
RELEASE_MEMBER = "results/body-acceptance/release.json"

_PRECISION_RULES: dict[str, tuple[str, ...]] = {
    "add_relu_fp16_v1": (
        "Compute a + b in FP32, round to FP16, then apply ReLU and write FP16.",
        "Inputs a and b are read-only; never mutate inputs in place.",
    ),
    "silu_fp16_dev_v1": (
        "Compute x / (1 + exp(-x)) in FP32 and round output to FP16.",
        "Input x is read-only.",
    ),
    "swiglu_fp16_v1": (
        "Compute silu(gate) in FP32 without early FP16 rounding before multiplying by up in FP32, then round output to FP16.",
        "Inputs gate and up are read-only.",
    ),
    "reduce_sum_v1": (
        "Accumulate row sum in FP32 across all N columns and write FP32 output [M, 1].",
        "Preserve all Wave64 lanes (offsets 32,16,8,4,2,1) and tail columns.",
    ),
    "softmax_v1": (
        "Compute row max and exp(x - max) sum in FP32 for numerical stability, normalize in FP32, and round output to FP16.",
        "Input x is read-only.",
    ),
    "rmsnorm_v1": (
        "Accumulate mean(x^2) in FP32 with eps=1e-5, apply rsqrt in FP32, scale by weight in FP32, and round output to FP16.",
        "Inputs x and weight are read-only.",
    ),
    "layernorm_compat_v1": (
        "Compute FP32 mean first, then centered variance sum((x - mean)^2) / N with eps=1e-5, apply affine gamma/beta in FP32, and round output to FP16.",
        "Inputs x, gamma, and beta are read-only.",
    ),
    "residual_rmsnorm_v1": (
        "Compute u = half(float(x) + float(residual)) with explicit FP16 rounding first, then RMSNorm(u, weight) in FP32 with eps=1e-5 and round output to FP16.",
        "Inputs x, residual, and weight are read-only.",
    ),
    "matmul_v1": (
        "Multiply A[M,K] * B[K,N] with FP32 accumulation (v_mmac_f32_16x16x16_f16 allowed), then round output Y[M,N] to FP16.",
        "Inputs a and b are read-only; cover all M, N, K including non-divisible tails.",
    ),
    "matmul_bias_silu_v1": (
        "Accumulate A*B in FP32, round c = half(acc), then d = half(float(c) + float(bias[j])), then y = half(silu(float(d))).",
        "Strictly preserve both intermediate FP16 roundings (c and d); inputs a, b, and bias are read-only.",
    ),
}

_DTYPE_TO_CTYPE = {
    ("float16", True): "const __half* __restrict__",
    ("float16", False): "__half* __restrict__",
    ("float32", True): "const float* __restrict__",
    ("float32", False): "float* __restrict__",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_archive(path: Path) -> Path:
    """Only linked Git worktrees may share the untracked default G0 archive."""
    if path != DEFAULT_FREEZE_ARCHIVE or path.exists() or not (ROOT / ".git").is_file():
        return path
    # Read only this checkout's Git metadata. A copied deployment without .git
    # must provide its own archive. Never search neighbouring checkouts.
    try:
        marker = (ROOT / ".git").read_text(encoding="utf-8").strip()
        if not marker.startswith("gitdir: "):
            return path
        gitdir = ROOT / marker.removeprefix("gitdir: ")
        common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except (OSError, UnicodeError):
        return path
    if common.name != ".git" or gitdir.resolve().parent != common / "worktrees":
        return path
    shared = common.parent / path.relative_to(ROOT)
    if not shared.is_file():
        return path
    # Never trust a different checkout merely because it has the same filename.
    if _file_sha256(shared) != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("shared frozen archive SHA-256 mismatch")
    return shared


def load_frozen_release(
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    path = _resolve_archive(Path(archive_path))
    if not path.is_file():
        raise FileNotFoundError(f"frozen 2b1d4ef archive not found: {path}")
    if verify_digest:
        actual = _file_sha256(path)
        if actual != EXPECTED_ARCHIVE_SHA256:
            raise ValueError(
                f"frozen archive SHA-256 mismatch: expected {EXPECTED_ARCHIVE_SHA256}, got {actual}"
            )
    with tarfile.open(path, "r:gz") as tf:
        member = tf.extractfile(RELEASE_MEMBER)
        if member is None:
            raise ValueError(f"missing {RELEASE_MEMBER} inside {path}")
        return json.loads(member.read().decode("utf-8"))


def load_frozen_g0_bundle(
    task_key: str,
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    """Extract a verified frozen 2b1d4ef G0 candidate bundle from acceptance-evidence.tar.gz."""
    path = _resolve_archive(Path(archive_path))
    release = load_frozen_release(path, verify_digest=verify_digest)
    tasks = release.get("tasks") or {}
    if task_key not in tasks:
        raise ValueError(f"task {task_key!r} not found in frozen 2b1d4ef release")
    g0_id = str(tasks[task_key]["g0"])
    manifest_member = f"results/source_candidates/{g0_id}/manifest.json"
    source_member = f"results/source_candidates/{g0_id}/source/generated.py"

    with tarfile.open(path, "r:gz") as tf:
        m_stream = tf.extractfile(manifest_member)
        s_stream = tf.extractfile(source_member)
        if m_stream is None or s_stream is None:
            raise ValueError(f"frozen G0 files missing for {task_key} ({g0_id}) in {path}")
        manifest_bytes = m_stream.read()
        source_bytes = s_stream.read()

    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("candidate_id") != g0_id or manifest.get("task_key") != task_key:
        raise ValueError(f"G0 manifest identity mismatch for {task_key}")
    expected_src_sha = manifest.get("files", {}).get("generated.py")
    actual_src_sha = hashlib.sha256(source_bytes).hexdigest()
    if expected_src_sha != actual_src_sha:
        raise ValueError(
            f"G0 generated.py digest mismatch for {task_key}: {expected_src_sha} != {actual_src_sha}"
        )
    return {
        "task_key": task_key,
        "g0_candidate_id": g0_id,
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_py": source_bytes.decode("utf-8"),
        "source_sha256": actual_src_sha,
        "release_entry": tasks[task_key],
    }


def _arg_ndim(task_key: str, arg_name: str, default_ndim: int, *,
              declared_axes: Sequence[str] | None = None) -> int:
    if declared_axes is not None:
        return len(declared_axes)
    if task_key in ("layernorm_compat_v1", "rmsnorm_v1", "residual_rmsnorm_v1") and arg_name in (
        "gamma", "beta", "weight"
    ):
        return 1
    if task_key == "matmul_bias_silu_v1" and arg_name == "bias":
        return 1
    if task_key in ("matmul_v1", "matmul_bias_silu_v1"):
        return 2
    return default_ndim


def build_task_abi_contract(
    task_key: str,
    *,
    shape_spec: str | Path | None = None,
) -> ABIContract:
    """Build the pointer-only HIP ABI contract directly from the registered TaskAdapter."""
    adapter = get_task_adapter(task_key)
    task = adapter.task
    if task is None:
        raise ValueError(f"task {task_key!r} has no WeeklyTask adapter")
    spec_arg = str(shape_spec) if shape_spec is not None else "configs/thesis_dev_v2_shapes.json"
    task_hash = adapter.contract_hash(spec_arg)
    axes = tuple(str(ax) for ax in task.dimensions)
    default_ndim = len(axes)
    input_axes = getattr(task.reference, "tensor_layout", {}).get("input_axes")
    if input_axes is not None:
        if (not isinstance(input_axes, (list, tuple)) or len(input_axes) != len(task.input_names)
                or any(not isinstance(row, (list, tuple)) or not row
                       or any(axis not in axes for axis in row) for row in input_axes)):
            raise ValueError("input_axes must describe each input using declared dimensions")

    args: list[TensorArgSpec] = []
    for i, name in enumerate(task.input_names):
        c_type = _DTYPE_TO_CTYPE[(task.input_dtype, True)]
        args.append(
            TensorArgSpec(
                name=str(name),
                role="input",
                dtype=str(task.input_dtype),
                c_type=c_type,
                is_const=True,
                ndim=_arg_ndim(task_key, str(name), default_ndim,
                               declared_axes=input_axes[i] if input_axes is not None else None),
            )
        )
    out_c_type = _DTYPE_TO_CTYPE[(task.output_dtype, False)]
    args.append(
        TensorArgSpec(
            name="output",
            role="output",
            dtype=str(task.output_dtype),
            c_type=out_c_type,
            is_const=False,
            ndim=2 if task_key in ("matmul_v1", "matmul_bias_silu_v1", "reduce_sum_v1") else default_ndim,
        )
    )
    rules = _PRECISION_RULES.get(task_key, (str(task.precision_description),))
    return ABIContract(
        task_key=task_key,
        task_hash=task_hash,
        axes=axes,
        args=tuple(args),
        numeric_profile=str(task.numeric_profile),
        precision_rules=rules,
    )


def initialize_portfolio_from_frozen_g0(
    task_key: str,
    *,
    shape_spec: str | Path | None = None,
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    verify_digest: bool = True,
) -> MultiShapePortfolio:
    """Create the Round-0 MultiShapePortfolio anchored on the frozen 2b1d4ef G0."""
    g0 = load_frozen_g0_bundle(task_key, archive_path=archive_path, verify_digest=verify_digest)
    abi = build_task_abi_contract(task_key, shape_spec=shape_spec)
    cfg = load_hip_regime_config()
    if task_key not in cfg["task_family_map"]:
        raise ValueError(f"task {task_key!r} is not registered in hip_multishape_regimes_v1.json")
    spec_version = "paired-agent-holdout-v1" if (shape_spec and "holdout" in str(shape_spec)) else "thesis-dev-v2-shapes"
    return MultiShapePortfolio(
        task_key=task_key,
        task_hash=abi.task_hash,
        shape_spec_version=spec_version,
        g0_candidate_id=g0["g0_candidate_id"],
        g0_source_py=g0["source_py"],
        abi=abi,
        variants={},
        custom_splits=(),
    )


def extract_live_g0_hip_artifacts(
    task_key: str,
    shapes: Sequence[Sequence[int]],
    plan: Mapping[str, Any],
    out_dir: Path | str,
    *,
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
) -> dict[str, Any]:
    """Intercept TileLang G0 compilation on BW1000 to dump per-shape .hip, .hsaco, and launch graphs."""
    try:
        import tilelang
        import torch
        import tvm_ffi
    except ImportError as exc:
        raise RuntimeError(
            "Live TileLang G0->HIP compilation requires BW1000 DTK/TileLang runtime; "
            "use offline frozen G0 portfolio or pre-extracted HIP fixtures on Windows"
        ) from exc

    from optimization.device_export import device_image
    from runner.compiler import load_candidate

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g0 = load_frozen_g0_bundle(task_key, archive_path=archive_path, verify_digest=True)
    abi = build_task_abi_contract(task_key)
    g0_py = out / "g0_generated.py"
    g0_py.write_text(g0["source_py"], encoding="utf-8", newline="\n")
    module = load_candidate(g0_py)
    adapter = get_task_adapter(task_key)
    task = adapter.task

    compile_original = tilelang.compile
    callback_original = tvm_ffi.get_global_func("tilelang_callback_hcu_compile")
    binaries: list[bytes] = []
    hip_sources: list[str] = []
    calls: list[dict[str, Any]] = []
    tensors: list[Any] = []

    def capture_binary(*args):
        data = callback_original(*args)
        binaries.append(device_image(bytes(data)))
        return data

    def trace_compile(*args, **kwargs):
        before = len(binaries)
        kernel = compile_original(*args, **kwargs)
        hip_sources.append(kernel.get_kernel_source())
        functions = list(kernel.adapter.device_mod.functions.items())
        if len(functions) != 1 or len(binaries) != before + 1:
            raise ValueError("expected one device binary and launch per G0 tilelang.compile call")
        symbol, func = functions[0]
        sizes = {str(k): int(v) for k, v in func.attrs["thread_extent"].items()}
        buffers = [kernel.prim_func.buffer_map[p].name for p in kernel.prim_func.params]
        params = [buffers.index(p.name) for p in func.params]

        def launch(*values):
            indices = []
            for index in params:
                tensor = values[index]
                idx = next((i for i, t in enumerate(tensors) if t is tensor), None)
                if idx is None:
                    idx = len(tensors)
                    tensors.append(tensor)
                indices.append(idx)
            calls.append({
                "binary": before,
                "symbol": symbol.name_hint,
                "args": indices,
                "grid": [sizes.get("blockIdx." + axis, 1) for axis in "xyz"],
                "block": [sizes.get("threadIdx." + axis, 1) for axis in "xyz"],
                "shared": int(func.attrs.get("dyn_shared_memory_buf", 0)),
            })

        return launch

    tilelang.compile = trace_compile
    tvm_ffi.register_global_func("tilelang_callback_hcu_compile", capture_binary, override=True)
    extracted: dict[str, Any] = {}
    try:
        for dims in shapes:
            binaries.clear()
            hip_sources.clear()
            calls.clear()
            shape_key = "x".join(str(int(d)) for d in dims)
            # Build meta tensors matching task contract.
            row = {ax: int(v) for ax, v in zip(abi.axes, dims)}
            row["pattern"] = "zeros"
            cpu_inputs = task.reference.make_inputs(row)
            meta_inputs = [torch.empty(t.shape, dtype=t.dtype, device="meta") for t in cpu_inputs]
            out_shape = task.output_shape(cpu_inputs)
            meta_out = torch.empty(out_shape, dtype=getattr(torch, task.output_dtype), device="meta")
            tensors[:] = [*meta_inputs, meta_out]
            fn = module.build(*[int(d) for d in dims], **dict(plan))
            fn(*tuple(tensors))

            hip_path = out / f"g0_{shape_key}.hip"
            hip_path.write_text(hip_sources[0], encoding="utf-8", newline="\n")
            hsaco_path = out / f"g0_{shape_key}.hsaco"
            hsaco_path.write_bytes(binaries[0])
            extracted[shape_key] = {
                "dims": [int(d) for d in dims],
                "hip_file": str(hip_path),
                "hsaco_file": str(hsaco_path),
                "graph": {
                    "binaries": [base64.b64encode(b).decode("ascii") for b in binaries],
                    "calls": list(calls),
                    "workspace": [
                        [list(t.shape), str(t.dtype).split(".")[-1]]
                        for t in tensors[len(meta_inputs) + 1 :]
                    ],
                },
            }
    finally:
        tilelang.compile = compile_original
        tvm_ffi.register_global_func("tilelang_callback_hcu_compile", callback_original, override=True)

    summary = {
        "task_key": task_key,
        "g0_candidate_id": g0["g0_candidate_id"],
        "abi": abi.to_dict(),
        "shapes": extracted,
    }
    (out / "g0_hip_seeds.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary
