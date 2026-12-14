"""Minimal BW1000/PyTorch smoke sample for Week 5 peer reproduction.

Runs a small FP32 ReduceSum and FP16 MatMul check on the currently visible
single HCU device, prints PCI identity, max absolute error, and elapsed time.
No hardcoded personal paths.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path


def query_pci_bus_id() -> str | None:
    try:
        lib = ctypes.CDLL("/opt/dtk/hip/lib/libamdhip64.so")
        lib.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        buf = ctypes.create_string_buffer(64)
        if lib.hipDeviceGetPCIBusId(buf, 64, 0) == 0:
            return buf.value.decode()
    except OSError:
        return None
    return None


def run_smoke(seed: int = 2026) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No HCU/HIP device visible (check source env/activate.sh and HIP_VISIBLE_DEVICES)")
    torch.manual_seed(seed)
    pci = query_pci_bus_id()
    props = torch.cuda.get_device_properties(0)

    # 1) FP32 ReduceSum smoke
    x = torch.randn((128, 4097), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    y = torch.sum(x, dim=-1, keepdim=True)
    torch.cuda.synchronize()
    reduce_us = (time.perf_counter_ns() - t0) / 1000.0
    reduce_err = float((y.cpu() - x.cpu().sum(dim=-1, keepdim=True)).abs().max().item())

    # 2) FP16 MatMul smoke (compared against FP32 accumulate -> FP16)
    a = torch.randn((256, 256), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((256, 256), device="cuda", dtype=torch.float16) * 0.1
    torch.cuda.synchronize()
    t1 = time.perf_counter_ns()
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    mm_us = (time.perf_counter_ns() - t1) / 1000.0
    ref_c = (a.float() @ b.float()).half()
    mm_err = float((c.float() - ref_c.float()).abs().max().item())

    return {
        "device_count": torch.cuda.device_count(),
        "pci_bus_id": pci,
        "device_name": props.name,
        "arch": getattr(props, "gcnArchName", None),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "reduce_sum_fp32_128x4097": {"single_call_us": round(reduce_us, 3), "max_abs_err_vs_cpu": reduce_err},
        "matmul_fp16_256x256x256": {"single_call_us": round(mm_us, 3), "max_abs_err_vs_fp32_acc": mm_err},
        "status": "passed" if (reduce_err < 1e-3 and mm_err < 5e-3) else "failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    result = run_smoke()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
