import ctypes, hashlib, json, os, sys, time, traceback
from pathlib import Path
from importlib.metadata import version

import torch
import tilelang
import tilelang.language as T

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/env'
OUT.mkdir(parents=True,exist_ok=True)

def verify_device():
    lib=ctypes.CDLL('/opt/dtk/hip/lib/libamdhip64.so')
    lib.hipDeviceGetPCIBusId.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
    buf=ctypes.create_string_buffer(64)
    assert lib.hipDeviceGetPCIBusId(buf,64,0)==0
    mapping=json.loads((ROOT/'env/device_mapping.json').read_text())
    assert buf.value.decode().lower()==mapping['assigned_pci_bus_id'].lower()
    assert torch.cuda.device_count()==1
    return buf.value.decode()

def build(n):
    @T.prim_func
    def main(A: T.Tensor((n,), 'float32'),
             B: T.Tensor((n,), 'float32'),
             C: T.Tensor((n,), 'float32')):
        with T.Kernel(T.ceildiv(n, 256), threads=128) as bx:
            for i in T.Parallel(256):
                j=bx*256+i
                if j<n:
                    C[j]=T.max(A[j]+B[j], T.float32(0))
    arch=torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    return tilelang.compile(main,target={'kind':'hcu','mcpu':arch})

def main():
    pci=verify_device()
    cases=[]
    compiled=[]
    for n in (1024,1003):
        start=time.perf_counter()
        kernel=build(n)
        compile_seconds=time.perf_counter()-start
        source=kernel.get_kernel_source()
        source_path=OUT/f'add_relu_{n}.hip'
        source_path.write_text(source)
        compiled.append({'N':n,'compile_seconds':compile_seconds,'source':str(source_path)})
        for seed in (0,1,2):
            g=torch.Generator(device='cuda')
            g.manual_seed(seed)
            a=torch.randn(n,device='cuda',dtype=torch.float32,generator=g)
            b=torch.randn(n,device='cuda',dtype=torch.float32,generator=g)
            olda,oldb=a.clone(),b.clone()
            y=torch.empty_like(a)
            kernel(a,b,y)
            torch.cuda.synchronize()
            expected=torch.relu(olda+oldb)
            assert y.shape==a.shape and y.dtype==torch.float32 and y.device==a.device
            assert torch.equal(a,olda) and torch.equal(b,oldb)
            torch.testing.assert_close(y,expected,rtol=1e-5,atol=1e-6)
            cases.append({'N':n,'seed':seed,'status':'passed','max_abs_error':float((y-expected).abs().max().item())})
    report=json.loads((OUT/'smoke.json').read_text())
    report['tilelang']={'version':tilelang.__version__,'file':tilelang.__file__,'commit':'28bb2c7e214323efdebefea7d4772970db48c6c0'}
    report['torch_distribution']=version('torch')
    report['hcu_kernel']={'status':'passed','task':'relu(a+b), fp32','target':'hcu','pci_bus_id':pci,'cases':cases,'compilation':compiled,'cold_compile_requested':os.getenv('TILELANG_DISABLE_CACHE')=='1','timing':'not_benchmarked'}
    report['timestamp']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print('HCU_KERNEL_SMOKE_PASSED')

if __name__=='__main__':
    main()
