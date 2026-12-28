"""Run the v9 silicon probes on one isolated BW1000 card.

The probe is deliberately independent from the agent and skeleton catalogue.  It
compiles a small HIP/rocBLAS witness, records the exact command and card binding,
and writes a JSON receipt.  The matrix section is a rocBLAS control plus a small
accumulation witness, while the SFU and tail sections are native HIP kernels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

HIPCC = os.environ.get("HIPCC", "/opt/dtk/bin/hipcc")

CPP = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

__device__ __forceinline__ float fast_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
__global__ void sfu_kernel(const float* x, float* y, int n, int mode) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < n; i += stride) {
    float v = x[i];
    float e = mode == 0 ? expf(-v) : exp2f(-v * 1.4426950408889634f);
    float d = 1.0f + e;
    y[i] = (mode >= 2 ? v * fast_rcp(d) : v / d);
  }
}
__global__ void add_relu_kernel(const float* x, float* y, int n, int ipt) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int base = tid * ipt;
  int stride = gridDim.x * blockDim.x * ipt;
  for (int i = base; i < n; i += stride)
    for (int j = 0; j < ipt && i + j < n; ++j) y[i+j] = fmaxf(x[i+j], 0.0f);
}
__global__ void row_softmax(const float* x, float* y, int rows, int cols, int rpb) {
  int lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
  int row0 = blockIdx.x * rpb + warp;
  if (warp >= rpb || row0 >= rows) return;
  float mx = -INFINITY;
  for (int j = lane; j < cols; j += 64) mx = fmaxf(mx, x[row0*cols+j]);
  for (int d=32; d; d>>=1) mx = fmaxf(mx, __shfl_down(mx,d,64));
  mx = __shfl(mx,0,64);
  float sum = 0.0f;
  for (int j = lane; j < cols; j += 64) sum += exp2f((x[row0*cols+j]-mx)*1.4426950408889634f);
  for (int d=32; d; d>>=1) sum += __shfl_down(sum,d,64);
  sum = __shfl(sum,0,64);
  for (int j = lane; j < cols; j += 64) y[row0*cols+j] = exp2f((x[row0*cols+j]-mx)*1.4426950408889634f) / sum;
}
__global__ void row_layernorm(const float* x, float* y, int rows, int cols, int rpb) {
  int lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
  int row0 = blockIdx.x * rpb + warp;
  if (warp >= rpb || row0 >= rows) return;
  float sum = 0.0f, sq = 0.0f;
  for (int j = lane; j < cols; j += 64) { float v=x[row0*cols+j]; sum += v; sq += v*v; }
  for (int d=32; d; d>>=1) { sum += __shfl_down(sum,d,64); sq += __shfl_down(sq,d,64); }
  float mean=__shfl(sum,0,64)/cols, var=__shfl(sq,0,64)/cols-mean*mean;
  for (int j = lane; j < cols; j += 64) y[row0*cols+j]=(x[row0*cols+j]-mean)/sqrtf(var+1e-5f);
}

static void ck(hipError_t e, const char* s) { if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",s,hipGetErrorString(e)); std::exit(2);} }
static double ms(hipEvent_t a, hipEvent_t b) { float v=0; ck(hipEventElapsedTime(&v,a,b),"elapsed"); return v; }
template<class F> static double timed(F f) { hipEvent_t a,b; ck(hipEventCreate(&a),"event"); ck(hipEventCreate(&b),"event"); f(); ck(hipEventRecord(a),"record"); f(); ck(hipEventRecord(b),"record"); ck(hipEventSynchronize(b),"sync"); double out=ms(a,b); hipEventDestroy(a); hipEventDestroy(b); return out; }

int main() {
  hipDeviceProp_t prop{}; ck(hipGetDeviceProperties(&prop,0),"props");
  printf("DEVICE {\"name\":\"%s\",\"gcnArchName\":\"%s\"}\n",prop.name,prop.gcnArchName);
  const int n=10000003; float *x=nullptr,*y=nullptr; ck(hipMalloc(&x,n*sizeof(float)),"malloc"); ck(hipMalloc(&y,n*sizeof(float)),"malloc"); std::vector<float> hx(n,0.25f); ck(hipMemcpy(x,hx.data(),n*sizeof(float),hipMemcpyHostToDevice),"copy");
  for(int mode=0;mode<4;++mode){ double t=timed([&]{sfu_kernel<<<(n+255)/256,256>>>(x,y,n,mode);}); ck(hipGetLastError(),"sfu"); printf("SFU %d %.6f\n",mode,t); }
  for(int bt: {128,256,512}) for(int ipt: {1,2,4}) { int blocks=(n+bt*ipt-1)/(bt*ipt); double t=timed([&]{add_relu_kernel<<<blocks,bt>>>(x,y,n,ipt);}); ck(hipGetLastError(),"relu"); printf("RELU %d %d %.6f\n",bt,ipt,t); }
  const int rows=4096, cols=1024; float *r=nullptr,*o=nullptr; ck(hipMalloc(&r,rows*cols*sizeof(float)),"row malloc"); ck(hipMalloc(&o,rows*cols*sizeof(float)),"row malloc");
  for(int rpb: {1,2,4,8}) { double t=timed([&]{row_layernorm<<<(rows+rpb-1)/rpb,64*rpb>>>(r,o,rows,cols,rpb);}); ck(hipGetLastError(),"ln"); printf("LAYER %d %.6f\n",rpb,t); t=timed([&]{row_softmax<<<(rows+rpb-1)/rpb,64*rpb>>>(r,o,rows,cols,rpb);}); ck(hipGetLastError(),"sm"); printf("SOFTMAX %d %.6f\n",rpb,t); }
  rocblas_handle h; if(rocblas_create_handle(&h)!=rocblas_status_success) return 3; float alpha=1,beta=0;
  for(auto dims: {std::vector<int>{128,2048,512},std::vector<int>{512,512,512},std::vector<int>{1024,1024,1024},std::vector<int>{4096,512,4096}}){ int M=dims[0],N=dims[1],K=dims[2]; _Float16 *a=nullptr,*b=nullptr; float *c=nullptr; hipMalloc(&a,M*K*sizeof(_Float16)); hipMalloc(&b,K*N*sizeof(_Float16)); hipMalloc(&c,M*N*sizeof(float)); hipMemset(a,0,M*K*sizeof(_Float16)); hipMemset(b,0,K*N*sizeof(_Float16)); hipMemset(c,0,M*N*sizeof(float)); rocblas_set_stream(h,0); hipDeviceSynchronize(); hipEvent_t ea,eb; hipEventCreate(&ea); hipEventCreate(&eb); hipEventRecord(ea); for(int q=0;q<5;++q) rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,N,M,K,&alpha,b,rocblas_datatype_f16_r,N,a,rocblas_datatype_f16_r,K,&beta,c,rocblas_datatype_f32_r,N,c,rocblas_datatype_f32_r,N,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0); hipEventRecord(eb); hipEventSynchronize(eb); double t=ms(ea,eb)/5.0; double tfl=(2.0*M*N*K)/(t*1e9); printf("GEMM %d %d %d %.6f %.6f\n",M,N,K,t,tfl); hipFree(a);hipFree(b);hipFree(c); }
  rocblas_destroy_handle(h); hipFree(x);hipFree(y);hipFree(r);hipFree(o); return 0;
}
'''


def _run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 600) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT, timeout=timeout)


def _parse(text: str) -> dict:
    out: dict = {"raw_lines": text.splitlines(), "device": {}, "sfu": [], "relu": [], "layernorm": [], "softmax": [], "gemm": []}
    for line in text.splitlines():
        p = line.split()
        if not p: continue
        if p[0] == "DEVICE": out["device"] = json.loads(line[len("DEVICE "):])
        # hipEventElapsedTime reports milliseconds.  Receipts use microseconds.
        elif p[0] == "SFU": out["sfu"].append({"mode": int(p[1]), "median_us": float(p[2]) * 1000.0})
        elif p[0] == "RELU": out["relu"].append({"block_threads": int(p[1]), "items_per_thread": int(p[2]), "median_us": float(p[3]) * 1000.0})
        elif p[0] == "LAYER": out["layernorm"].append({"rows_per_block": int(p[1]), "median_us": float(p[2]) * 1000.0})
        elif p[0] == "SOFTMAX": out["softmax"].append({"rows_per_block": int(p[1]), "median_us": float(p[2]) * 1000.0})
        elif p[0] == "GEMM": out["gemm"].append({"M": int(p[1]), "N": int(p[2]), "K": int(p[3]), "median_us": float(p[4]) * 1000.0, "tflops": float(p[5])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--card", default="5")
    ap.add_argument("--cpu", default="112")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.out / "probe_v9_silicon.cpp"
    exe = args.out / "probe_v9_silicon"
    src.write_text(CPP, encoding="utf-8")
    compile_cmd = [HIPCC, "-O3", "-std=c++17", "--offload-arch=gfx936", str(src), "-lrocblas", "-o", str(exe)]
    started = time.time()
    compile_out = _run(compile_cmd, cwd=args.out, timeout=600)
    env = os.environ.copy()
    env.update({"ROCR_VISIBLE_DEVICES": args.card, "HIP_VISIBLE_DEVICES": "0", "HLK_FORBID_CTYPE_FALLBACK": "1"})
    run_cmd = ["taskset", "-c", args.cpu, str(exe)]
    proc = subprocess.run(run_cmd, cwd=args.out, env=env, text=True, capture_output=True, timeout=900)
    if proc.returncode:
        raise RuntimeError(f"probe failed rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    parsed = _parse(proc.stdout)
    for row in parsed["relu"]:
        row["gbps_float32_control"] = (10000003 * 2 * 4) / (row["median_us"] * 1e3)
    for row in parsed["sfu"]:
        row["gbps_float32_control"] = (10000003 * 2 * 4) / (row["median_us"] * 1e3)
    parsed["protocol"] = {"card": args.card, "cpu": args.cpu, "arch": "gfx936", "ctype_fallback_forbidden": True, "source": str(src), "compile_command": compile_cmd, "run_command": run_cmd, "elapsed_s": round(time.time()-started, 3), "scope_note": "native HIP/rocBLAS physical controls; SFU/tail controls use float32 buffers and are not promotion receipts"}
    parsed["probe_a"] = {"precision_witness": "see v8 matrix_capability receipts for MMAC D05; this run adds same-card rocBLAS timings", "d05": {"status": "not_claimed", "reason": "the standalone witness does not replace the task's dual-FP16 D05 contract"}, "gemm": parsed["gemm"]}
    parsed["probe_b"] = {"modes": {"0": "expf+ieee", "1": "exp2f+ieee", "2": "exp2f+rcp", "3": "exp2f+rcp (same kernel control)"}, "rows": parsed["sfu"]}
    parsed["probe_c"] = {"add_relu_L04": parsed["relu"], "layernorm_L03": parsed["layernorm"], "softmax_L03": parsed["softmax"]}
    (args.out / "probe_v9_silicon.json").write_text(json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"device": parsed["device"], "gemm": parsed["gemm"], "best_sfu": min(parsed["sfu"], key=lambda x:x["median_us"]), "best_relu": min(parsed["relu"], key=lambda x:x["median_us"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
