"""Gate 1 DTK hipcc compiler backend and multi-shape HCU_DEVICE_PACKAGE exporter."""
from __future__ import annotations

import base64
import copy
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from optimization.device_export import device_image
from optimization.hip_isa_pmc import analyze_gfx936_assembly
from optimization.hip_multishape import (
    ABIContract,
    HIPLaunchSpec,
    MultiShapePortfolio,
    classify_operator_shape,
    resolve_launch_calls,
)
from runner.contract import ROOT
from runner.device_package import LaunchGraph, checked_graph, prepare_launch


@dataclass(frozen=True)
class CompiledHIPArtifact:
    elf_bytes: bytes
    asm_text: str | None = None
    compile_log: str = ""


class HIPCompilerBackend(Protocol):
    def compile_code_object(
        self,
        source_text: str,
        work_dir: Path,
        stem: str,
        *,
        include_dirs: Sequence[Path] = (),
        emit_assembly: bool = False,
    ) -> CompiledHIPArtifact: ...


class DTKHipccBackend:
    """Invoke BW1000 DTK hipcc for gfx936 code object (.hsaco) and assembly (-S) generation."""

    def __init__(
        self,
        hipcc_bin: str = "/opt/dtk/bin/hipcc",
        arch: str = "gfx936",
        timeout_seconds: int = 120,
    ) -> None:
        self.hipcc_bin = hipcc_bin
        self.arch = arch
        self.timeout_seconds = timeout_seconds

    def compile_code_object(
        self,
        source_text: str,
        work_dir: Path,
        stem: str,
        *,
        include_dirs: Sequence[Path] = (),
        emit_assembly: bool = False,
    ) -> CompiledHIPArtifact:
        work_dir.mkdir(parents=True, exist_ok=True)
        src_path = work_dir / f"{stem}.hip"
        hsaco_path = work_dir / f"{stem}.hsaco"
        src_path.write_text(source_text, encoding="utf-8", newline="\n")

        inc_flags: list[str] = []
        for inc in include_dirs:
            inc_flags.extend(["-I", str(inc)])
        for rel_inc in (
            "third_party/tilelang-hygon/src",
            "third_party/tilelang-hygon/src/tl_templates/hcu",
            "third_party/tilelang-hygon/src/tl_templates/hip",
        ):
            inc_dir = ROOT / rel_inc
            if inc_dir.is_dir():
                inc_flags.extend(["-I", str(inc_dir)])

        cmd = [
            self.hipcc_bin,
            "--genco",
            "-O3",
            "-std=c++17",
            f"--offload-arch={self.arch}",
            *inc_flags,
            str(src_path),
            "-o",
            str(hsaco_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 or not hsaco_path.is_file():
            raise RuntimeError(f"hipcc --genco failed (exit {proc.returncode}):\n{log.strip()[-1200:]}")
        elf = device_image(hsaco_path.read_bytes())

        asm_text: str | None = None
        if emit_assembly:
            asm_path = work_dir / f"{stem}.s"
            asm_cmd = [
                self.hipcc_bin,
                "-S",
                "--cuda-device-only",
                "-O3",
                "-std=c++17",
                f"--offload-arch={self.arch}",
                *inc_flags,
                str(src_path),
                "-o",
                str(asm_path),
            ]
            asm_proc = subprocess.run(
                asm_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if asm_proc.returncode == 0 and asm_path.is_file():
                asm_text = asm_path.read_text(encoding="utf-8", errors="replace")

        return CompiledHIPArtifact(elf_bytes=elf, asm_text=asm_text, compile_log=log)


def make_synthetic_amdgpu_elf(tag: bytes) -> bytes:
    """Create a valid minimal 64-bit little-endian AMDGPU (e_machine=224) ELF header for offline tests."""
    digest = hashlib.sha256(tag).digest()
    buf = bytearray(96)
    buf[0:6] = b"\x7fELF\x02\x01"
    buf[6] = 1
    buf[16:18] = (2).to_bytes(2, "little")
    buf[18:20] = (224).to_bytes(2, "little")  # EM_AMDGPU = 224
    buf[64:96] = digest
    return bytes(buf)


class MockHipccBackend:
    """Deterministic offline compiler backend for Windows/CI testing without DTK hipcc."""

    def __init__(self, *, asm_template: str | None = None, fail_if_contains: str | None = None) -> None:
        self.asm_template = asm_template or (
            ".amdhsa_next_free_vgpr 64\n"
            ".amdhsa_next_free_sgpr 48\n"
            ".amdhsa_private_segment_fixed_size 0\n"
            ".amdhsa_group_segment_fixed_size 16384\n"
            "global_load_dwordx4 v[0:3], v[4:5], off\n"
            "ds_read_b128 v[8:11], v12\n"
            "v_mmac_f32_16x16x16_f16 v[16:19], v[0:1], v[2:3], v[16:19]\n"
            "s_waitcnt vmcnt(0)\n"
            "s_barrier\n"
        )
        self.fail_if_contains = fail_if_contains
        self.calls: list[str] = []

    def compile_code_object(
        self,
        source_text: str,
        work_dir: Path,
        stem: str,
        *,
        include_dirs: Sequence[Path] = (),
        emit_assembly: bool = False,
    ) -> CompiledHIPArtifact:
        self.calls.append(stem)
        if self.fail_if_contains and self.fail_if_contains in source_text:
            raise RuntimeError(f"hipcc mock error: forbidden token {self.fail_if_contains!r} in {stem}")
        elf = make_synthetic_amdgpu_elf((stem + "\n" + source_text).encode("utf-8"))
        return CompiledHIPArtifact(elf_bytes=elf, asm_text=self.asm_template if emit_assembly else None)


def export_portfolio_device_package(
    portfolio: MultiShapePortfolio,
    cases: Mapping[str, Mapping[str, Any]],
    g0_graphs: Mapping[str, Mapping[str, Any]],
    work_dir: Path,
    *,
    compiler: HIPCompilerBackend | None = None,
    include_dirs: Sequence[Path] = (),
    candidate_manifest_sha256: str = "",
    plan: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compile optimized regimes to gfx936 ELF and preserve untouched G0 graphs bit-for-bit."""
    backend = compiler if compiler is not None else DTKHipccBackend()
    out_cases: dict[str, dict[str, Any]] = {}
    isa_by_regime: dict[str, dict[str, Any]] = {}
    is_matmul = portfolio.task_key in ("matmul_v1", "matmul_bias_silu_v1")

    for case_key, case_row in cases.items():
        dims = [int(d) for d in case_row["shape"]]
        io_specs = case_row["io"]
        route = classify_operator_shape(
            portfolio.task_key,
            dims,
            custom_splits=portfolio.custom_splits,
            regime_mode=portfolio.regime_mode,
        )
        regime_id = route["regime_id"]
        variant = portfolio.variants.get(regime_id)
        # Match the generated dispatcher. A default HIP implementation precedes G0.
        if variant is None and "__default__" in portfolio.variants:
            regime_id = "__default__"
            variant = portfolio.variants[regime_id]

        if variant is None:
            if case_key not in g0_graphs:
                raise ValueError(f"missing frozen G0 graph for untouched case {case_key!r}")
            graph = copy.deepcopy(dict(g0_graphs[case_key]))
            checked_graph(graph, len(io_specs))
        else:
            resolved = variant.launch_spec.resolve_for_dims(portfolio.abi.axes, dims, len(io_specs))
            preamble = portfolio.abi.render_abi_preamble(dims, variant.launch_spec.symbol)
            full_source = preamble + "\n" + variant.hip_source
            need_asm = regime_id not in isa_by_regime
            artifact = backend.compile_code_object(
                full_source,
                work_dir / regime_id,
                f"{regime_id}_{case_key}",
                include_dirs=include_dirs,
                emit_assembly=need_asm,
            )
            graph = {
                "binaries": [base64.b64encode(artifact.elf_bytes).decode("ascii")],
                "calls": resolve_launch_calls(resolved, binary=0),
                "workspace": resolved["workspace"],
            }
            checked_graph(graph, len(io_specs))
            if need_asm and artifact.asm_text is not None:
                block_threads = resolved["block"][0] * resolved["block"][1] * resolved["block"][2]
                isa_by_regime[regime_id] = analyze_gfx936_assembly(
                    artifact.asm_text,
                    block_threads=block_threads,
                    dynamic_lds_bytes=resolved["shared"],
                    is_matmul=is_matmul,
                )

        out_cases[case_key] = {**dict(case_row), "graph": graph, "regime_id": regime_id}

    package = {
        "schema_version": 1,
        "manifest": candidate_manifest_sha256,
        "plan": dict(plan or {"block": 256, "threads": 128}),
        "exporter": "optimization.hip_compiler:export_portfolio_device_package",
        "cases": out_cases,
    }
    return package, isa_by_regime


def prepare_hip_launch(graph: LaunchGraph):
    """Apply one launcher policy to generation, candidate checks and full evaluations."""
    strict = os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1"
    try:
        launch = prepare_launch(graph)
    except Exception as exc:
        if strict:
            raise RuntimeError("native HIP launcher failed and ctypes fallback is forbidden") from exc
        return graph
    # Workspace or multi-launch graphs can return the generic graph without an exception.
    if strict and launch is graph:
        raise RuntimeError("native HIP launcher required but the graph uses ctypes")
    return launch


def build_live_hip_callable(
    *,
    abi: ABIContract,
    dims: Sequence[int],
    hip_source: str,
    launch_spec: HIPLaunchSpec,
    include_dirs: Sequence[Path] = (),
    compiler: HIPCompilerBackend | None = None,
) -> Any:
    """Compile one shape-specialized HIP kernel on host and wrap it via runner.device_package.LaunchGraph."""
    import tempfile

    backend = compiler if compiler is not None else DTKHipccBackend()
    resolved = launch_spec.resolve_for_dims(abi.axes, dims, len(abi.args))
    preamble = abi.render_abi_preamble(dims, launch_spec.symbol)
    full_source = preamble + "\n" + hip_source
    with tempfile.TemporaryDirectory(prefix="hlk_hip_live_") as tmp:
        artifact = backend.compile_code_object(
            full_source,
            Path(tmp),
            f"{launch_spec.symbol}_{'x'.join(map(str, dims))}",
            include_dirs=include_dirs,
            emit_assembly=False,
        )
    graph = {
        "binaries": [base64.b64encode(artifact.elf_bytes).decode("ascii")],
        "calls": resolve_launch_calls(resolved, binary=0),
        "workspace": resolved["workspace"],
    }
    io_stub = [[list(dims), arg.dtype] for arg in abi.args]
    checked_graph(graph, len(io_stub))
    lg = LaunchGraph(graph, io_stub)
    fn = prepare_hip_launch(lg)

    def wrapped(*args):
        return fn(*args)

    wrapped.get_kernel_source = lambda: full_source
    wrapped.__hcu_device_graph__ = graph
    wrapped.__hcu_launch_backend__ = "ctypes" if fn is lg else "prepared"
    return wrapped
