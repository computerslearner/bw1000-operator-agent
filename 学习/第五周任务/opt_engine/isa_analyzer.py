"""ISA assembly-level static analyzer for BW1000 (gfx936).

Compiles candidate HIP device code to gfx936 assembly (`hipcc -S --cuda-device-only`)
or parses an existing `.s` assembly string, extracting ONLY the 8 high-signal
instruction & metadata metrics that actually govern GPU performance:
1. Exact `.amdhsa_*` / YAML register & scratch counts (VGPR, SGPR, AGPR=0, scratch)
2. Global load width mix (`dwordx4` 128b vs `dwordx2` 64b vs `dword` 32b vs 16b)
3. Global store width mix
4. LDS read width mix (`ds_read_b128/b64` vs `b32` vs `u16/i16`)
5. LDS write width mix (`ds_write_b128/b64` vs `b32` vs `b16`)
6. Matrix instruction count (`v_mmac_*`)
7. Wave64 intra-wave shuffle/reduce ops (`ds_swizzle`, `ds_bpermute`, `v_permlane`, `v_readlane`)
8. Synchronization density (`s_barrier`, `s_waitcnt`) + concise `isa_flags` warnings.

Full `.s` assembly is saved to disk for human audit and NEVER dumped to the LLM.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _ratio(wide: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(wide / total, 4)


def _estimate_gfx936_occupancy(
    vgpr_count: int | None,
    static_lds_bytes: int,
    block_threads: int | None,
) -> dict[str, Any]:
    """Compute exact gfx936 residency (waves/SIMD and blocks/CU) from VGPR + LDS + block size."""
    waves_per_simd_vgpr: int | None = None
    max_waves_cu_vgpr: int | None = None
    if vgpr_count is not None and vgpr_count > 0:
        aligned = ((vgpr_count + 3) // 4) * 4
        waves_per_simd_vgpr = max(1, min(10, 256 // aligned))
        max_waves_cu_vgpr = 4 * waves_per_simd_vgpr

    max_blocks_lds = (65536 // static_lds_bytes) if static_lds_bytes > 0 else 16
    block_waves: int | None = None
    max_blocks_vgpr: int | None = None
    blocks_per_cu: int | None = None
    if block_threads is not None and block_threads > 0:
        block_waves = max(1, (block_threads + 63) // 64)
        if max_waves_cu_vgpr is not None:
            max_blocks_vgpr = max(1, max_waves_cu_vgpr // block_waves)
            blocks_per_cu = min(max_blocks_vgpr, max(1, max_blocks_lds))
    return {
        "block_threads": block_threads,
        "block_waves": block_waves,
        "waves_per_simd_vgpr": waves_per_simd_vgpr,
        "max_blocks_per_cu_vgpr": max_blocks_vgpr,
        "max_blocks_per_cu_lds": max_blocks_lds,
        "blocks_per_cu": blocks_per_cu,
    }


def analyze_gfx936_assembly(
    asm_text: str,
    *,
    operator_kind: str = "unknown",
    block_threads: int | None = None,
) -> dict[str, Any]:
    """Parse gfx936 AMDGCN assembly into a compact, high-signal ISA summary."""
    text = asm_text or ""

    # 1) Metadata: VGPR / SGPR / AGPR / scratch / LDS
    vgpr_matches = [int(m) for m in re.findall(r"\.(?:amdhsa_next_free_vgpr|vgpr_count:)\s*(\d+)", text)]
    sgpr_matches = [int(m) for m in re.findall(r"\.(?:amdhsa_next_free_sgpr|sgpr_count:)\s*(\d+)", text)]
    agpr_matches = [int(m) for m in re.findall(r"\.(?:amdhsa_accum_offset|agpr_count:)\s*(\d+)", text)]
    scratch_matches = [int(m) for m in re.findall(r"\.(?:amdhsa_private_segment_fixed_size|private_segment_fixed_size:)\s*(\d+)", text)]
    lds_matches = [int(m) for m in re.findall(r"\.(?:amdhsa_group_segment_fixed_size|group_segment_fixed_size:)\s*(\d+)", text)]

    vgpr_count = max(vgpr_matches) if vgpr_matches else None
    sgpr_count = max(sgpr_matches) if sgpr_matches else None
    agpr_count = max(agpr_matches) if agpr_matches else 0
    scratch_bytes = max(scratch_matches) if scratch_matches else 0
    static_lds_bytes = max(lds_matches) if lds_matches else 0

    # 2) Instruction-level counts (ignore comment / directive lines)
    gload = {"vec4_128b": 0, "vec2_64b": 0, "scalar_32b": 0, "narrow_16b": 0}
    gstore = {"vec4_128b": 0, "vec2_64b": 0, "scalar_32b": 0, "narrow_16b": 0}
    lds_r = {"wide_64_128b": 0, "word_32b": 0, "narrow_16b": 0}
    lds_w = {"wide_64_128b": 0, "word_32b": 0, "narrow_16b": 0}

    v_mmac_count = 0
    wave_shfl_count = 0
    s_barrier_count = 0
    s_waitcnt_count = 0
    cur_mmac_burst = 0
    max_mmac_burst = 0
    lgkm_waits_near_mmac = 0
    recent_lgkm_wait = 0

    for raw_line in text.splitlines():
        line = raw_line.split(";")[0].strip()
        if not line or line.startswith((".", "/", "#")) or line.endswith(":"):
            continue
        tok = line.split()[0].lower()

        # Track v_mmac burst & lgkmcnt wait interleaving
        if tok.startswith(("v_mmac_", "v_mfma_")):
            cur_mmac_burst += 1
            if cur_mmac_burst > max_mmac_burst:
                max_mmac_burst = cur_mmac_burst
            if recent_lgkm_wait > 0:
                lgkm_waits_near_mmac += 1
                recent_lgkm_wait = 0
        else:
            if tok in ("s_waitcnt", "s_barrier"):
                cur_mmac_burst = 0
            if recent_lgkm_wait > 0:
                recent_lgkm_wait -= 1
            if tok == "s_waitcnt" and "lgkmcnt" in line.lower():
                recent_lgkm_wait = 3

        # Global / buffer / flat loads
        if tok.startswith(("global_load_", "buffer_load_", "flat_load_")):
            if "dwordx4" in tok:
                gload["vec4_128b"] += 1
            elif "dwordx2" in tok or "dwordx3" in tok:
                gload["vec2_64b"] += 1
            elif tok.endswith("_dword") or "_dword_" in tok:
                gload["scalar_32b"] += 1
            elif any(k in tok for k in ("ushort", "sshort", "short", "ubyte", "sbyte", "d16")):
                gload["narrow_16b"] += 1

        # Global / buffer / flat stores
        elif tok.startswith(("global_store_", "buffer_store_", "flat_store_")):
            if "dwordx4" in tok:
                gstore["vec4_128b"] += 1
            elif "dwordx2" in tok or "dwordx3" in tok:
                gstore["vec2_64b"] += 1
            elif tok.endswith("_dword") or "_dword_" in tok:
                gstore["scalar_32b"] += 1
            elif any(k in tok for k in ("short", "byte", "d16")):
                gstore["narrow_16b"] += 1

        # LDS reads
        elif tok.startswith("ds_read"):
            if any(k in tok for k in ("b128", "b96", "b64", "2st64")):
                lds_r["wide_64_128b"] += 1
            elif "b32" in tok:
                lds_r["word_32b"] += 1
            elif any(k in tok for k in ("u16", "i16", "b16", "u8", "i8", "d16")):
                lds_r["narrow_16b"] += 1

        # LDS writes
        elif tok.startswith("ds_write"):
            if any(k in tok for k in ("b128", "b96", "b64", "2st64")):
                lds_w["wide_64_128b"] += 1
            elif "b32" in tok:
                lds_w["word_32b"] += 1
            elif any(k in tok for k in ("b16", "b8", "d16")):
                lds_w["narrow_16b"] += 1

        # Matrix ops
        elif tok.startswith(("v_mmac_", "v_mfma_")):
            v_mmac_count += 1

        # Wave64 intra-wave reduction / shuffle ops
        elif tok.startswith(("ds_swizzle", "ds_bpermute", "ds_permute", "v_permlane", "v_readlane", "v_mov_b32_dpp")):
            wave_shfl_count += 1
        elif "dpp:" in line.lower():
            wave_shfl_count += 1

        # Sync & wait
        elif tok == "s_barrier":
            s_barrier_count += 1
        elif tok == "s_waitcnt":
            s_waitcnt_count += 1

    total_gload = sum(gload.values())
    total_gstore = sum(gstore.values())
    total_lds_r = sum(lds_r.values())
    total_lds_w = sum(lds_w.values())

    gload_vec_ratio = _ratio(gload["vec4_128b"] + gload["vec2_64b"], total_gload)
    gload_vec4_ratio = _ratio(gload["vec4_128b"], total_gload)
    gstore_vec_ratio = _ratio(gstore["vec4_128b"] + gstore["vec2_64b"], total_gstore)
    lds_r_wide_ratio = _ratio(lds_r["wide_64_128b"], total_lds_r)
    lds_w_wide_ratio = _ratio(lds_w["wide_64_128b"], total_lds_w)

    if block_threads is None:
        m_flat = re.findall(r"\.max_flat_workgroup_size:\s*(\d+)", text)
        if m_flat:
            cand_bt = max(int(x) for x in m_flat)
            if 64 <= cand_bt <= 1024:
                block_threads = cand_bt
    occ = _estimate_gfx936_occupancy(vgpr_count, static_lds_bytes, block_threads)

    flags: list[str] = []
    if scratch_bytes > 0:
        flags.append(f"REGISTER_SPILL_IN_ISA: private_segment_fixed_size={scratch_bytes}B")
    if vgpr_count is not None and vgpr_count > 128:
        flags.append(f"HIGH_VGPR_CAPS_RESIDENCY: vgpr={vgpr_count} (>128 caps gfx936 residency to 4 waves/CU)")
    if occ["blocks_per_cu"] == 1:
        flags.append(
            f"LOW_CU_RESIDENCY_1_BLK: blocks_per_cu=1 (block_threads={occ['block_threads']}, vgpr={vgpr_count}, lds={static_lds_bytes}B) -> no 2nd block on CU to hide global/barrier stalls"
        )
    if sgpr_count is not None and sgpr_count > 80:
        flags.append(f"HIGH_SGPR_USAGE: sgpr={sgpr_count} (>80 approaches per-wave limit 104)")
    if total_gload > 0 and (gload["vec4_128b"] + gload["vec2_64b"]) == 0:
        flags.append("ZERO_WIDE_GLOBAL_LOAD: 100% scalar global loads (no dwordx4/dwordx2)")
    elif operator_kind == "matmul" and total_gload >= 4 and gload["vec2_64b"] > gload["vec4_128b"]:
        flags.append(
            f"SUBOPTIMAL_64B_GLOBAL_LOAD: vec2_64b={gload['vec2_64b']} > vec4_128b={gload['vec4_128b']} (use 128-bit uint4 loads to halve global load instructions)"
        )
    if total_lds_r >= 4 and lds_r["narrow_16b"] > lds_r["wide_64_128b"]:
        flags.append(
            f"NARROW_16B_LDS_READS: {lds_r['narrow_16b']}/{total_lds_r} LDS reads are 16-bit u16 instead of b64/b128"
        )
    if total_lds_w >= 4 and lds_w["narrow_16b"] > lds_w["wide_64_128b"]:
        flags.append(
            f"NARROW_16B_LDS_WRITES: {lds_w['narrow_16b']}/{total_lds_w} LDS writes are 16-bit b16 instead of b64/b128"
        )
    if operator_kind == "matmul" and v_mmac_count == 0:
        flags.append("MISSING_V_MMAC_IN_ISA: 0 v_mmac instructions emitted")
    if operator_kind == "matmul" and v_mmac_count >= 16 and lgkm_waits_near_mmac >= 4:
        flags.append(
            f"SERIALIZED_WAITCNT_STAIRCASE: {lgkm_waits_near_mmac} lgkmcnt waits directly stall v_mmac (max_burst={max_mmac_burst}); reorder/ping-pong LDS reads"
        )
    if operator_kind == "matmul" and total_gstore >= 4 and gstore["narrow_16b"] == total_gstore:
        flags.append("SCALAR_16B_C_STORE: epilogue writes C with 16-bit scalar stores instead of vectorized stores")

    return {
        "isa_arch": "gfx936",
        "registers": {
            "vgpr": vgpr_count,
            "sgpr": sgpr_count,
            "agpr": agpr_count,
            "scratch_bytes": scratch_bytes,
            "static_lds_bytes": static_lds_bytes,
        },
        "occupancy": occ,
        "global_load": {**gload, "wide_ratio": gload_vec_ratio, "vec4_128b_ratio": gload_vec4_ratio},
        "global_store": {**gstore, "wide_ratio": gstore_vec_ratio},
        "lds_read": {**lds_r, "wide_ratio": lds_r_wide_ratio},
        "lds_write": {**lds_w, "wide_ratio": lds_w_wide_ratio},
        "v_mmac_count": v_mmac_count,
        "mmac_interleave": {
            "max_mmac_burst": max_mmac_burst,
            "lgkm_waits_near_mmac": lgkm_waits_near_mmac,
            "mmac_per_waitcnt": round(v_mmac_count / max(s_waitcnt_count, 1), 2),
        },
        "wave_shfl_count": wave_shfl_count,
        "sync": {"s_barrier": s_barrier_count, "s_waitcnt": s_waitcnt_count},
        "isa_flags": flags[:5],
    }


def compile_and_analyze_hip_isa(
    hip_source: str,
    *,
    operator_kind: str = "unknown",
    include_dirs: list[str] | None = None,
    save_asm_path: Path | None = None,
    hipcc_bin: str = "/opt/dtk/bin/hipcc",
    arch: str = "gfx936",
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile HIP device source to gfx936 `.s` assembly and return compact ISA summary."""
    if not hip_source or not hip_source.strip():
        return {"status": "skipped", "reason": "empty_hip_source"}
    if not Path(hipcc_bin).is_file():
        return {"status": "unavailable", "reason": f"hipcc not found at {hipcc_bin}"}

    # Strip PyTorch host-only headers/functions if inline C++ extension source is passed,
    # and append explicit template instantiations so `hipcc -S` emits real gfx936 ISA.
    device_src = hip_source
    if "#include <torch/extension.h>" in device_src:
        red_insts = sorted(set(re.findall(r"launch_cfg<(\d+,\s*\d+,\s*(?:true|false))>", device_src)))
        mmac_insts = sorted(set(re.findall(r"launch_mmac<(\d+,\s*\d+,\s*\d+,\s*\d+,\s*\d+,\s*\d+,\s*(?:true|false))>", device_src)))
        lines = []
        host_lines = []
        in_host = False
        for ln in device_src.splitlines():
            if any(h in ln for h in ("#include <torch/extension.h>", "#include <ATen/cuda/CUDAContext.h>")):
                continue
            if ln.strip() in ("namespace {", "}  // namespace"):
                continue
            if ln.startswith(("void hip_reduce_sum_fp32(", "void hip_mmac_gemm_fp16(", "static torch::Tensor ", "inline float* get_")):
                in_host = True
            if in_host:
                host_lines.append(ln)
            else:
                lines.append(ln)
        for inst in red_insts[:1]:
            lines.append(f"template __global__ void hip_reduce_sum_fp32_kernel<{inst}>(const float*, float*, int64_t, int64_t);")
        for inst in mmac_insts[:1]:
            lines.append(f"template __global__ void hip_mmac_gemm_aligned_kernel<{inst}>(const __half*, const __half*, __half*, int, int, int);")

        # Generic explicit instantiation for arbitrary LLM-authored templated __global__ kernels
        if not red_insts and not mmac_insts:
            dev_blob = "\n".join(lines)
            host_blob = "\n".join(host_lines)
            tpl_defs = re.findall(
                r"template\s*<[^>]+>\s*__global__(?:\s+__launch_bounds__\([^)]*\))?\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
                dev_blob,
                flags=re.S,
            )
            added: set[tuple[str, str]] = set()
            for kname, kparams in tpl_defs:
                for targs in re.findall(rf"\b{re.escape(kname)}\s*<([^<>]+)>\s*(?:\)\s*,|<<<)", host_blob):
                    key = (kname, targs.strip())
                    if key not in added:
                        added.add(key)
                        clean_params = " ".join(kparams.split())
                        lines.append(f"template __global__ void {kname}<{targs.strip()}>({clean_params});")
                        break
        device_src = "\n".join(lines) + "\n"

    work_root = str(tmp_dir) if tmp_dir is not None else os.environ.get("TMPDIR")
    if work_root:
        Path(work_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_root) as td:
        src_p = Path(td) / "kernel.hip"
        asm_p = Path(td) / "kernel.s"
        src_p.write_text(device_src, encoding="utf-8")
        cmd = [
            hipcc_bin, "-S", "--cuda-device-only",
            f"--offload-arch={arch}", "-std=c++17", "-O3",
        ]
        for inc in (include_dirs or []):
            cmd.extend(["-I", str(inc)])
        cmd.extend([str(src_p), "-o", str(asm_p)])
        env = dict(os.environ)
        if work_root:
            env["TMPDIR"] = work_root
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)
        if proc.returncode != 0 or not asm_p.is_file():
            return {
                "status": "compile_failed",
                "error_tail": (proc.stderr or proc.stdout or "")[-400:],
            }
        asm_text = asm_p.read_text(encoding="utf-8", errors="ignore")
        if save_asm_path is not None:
            save_asm_path.parent.mkdir(parents=True, exist_ok=True)
            save_asm_path.write_text(asm_text, encoding="utf-8")
        # Auto-infer block_threads from __launch_bounds__(N) when present
        inferred_bt: int | None = None
        lb_nums = [int(m) for m in re.findall(r"__launch_bounds__\(\s*(\d+)", hip_source)]
        if lb_nums:
            inferred_bt = max(lb_nums)
        summary = analyze_gfx936_assembly(asm_text, operator_kind=operator_kind, block_threads=inferred_bt)
        summary["status"] = "ok"
        return summary
