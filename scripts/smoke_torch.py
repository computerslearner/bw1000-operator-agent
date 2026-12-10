import ctypes, json, platform, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
lib=ctypes.CDLL('/opt/dtk/hip/lib/libamdhip64.so')
lib.hipGetDeviceCount.argtypes=[ctypes.POINTER(ctypes.c_int)]
lib.hipDeviceGetPCIBusId.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
n=ctypes.c_int()
assert lib.hipGetDeviceCount(ctypes.byref(n))==0
assert n.value==1, f'Expected one visible device, got {n.value}'
bus=ctypes.create_string_buffer(64)
assert lib.hipDeviceGetPCIBusId(bus,64,0)==0
mapping=json.loads((root/'env/device_mapping.json').read_text())
assert bus.value.decode().lower()==mapping['assigned_pci_bus_id'].lower(),bus.value
import torch
assert torch.cuda.is_available()
assert torch.cuda.device_count()==1
a=torch.arange(16,device='cuda',dtype=torch.float32)
b=torch.ones_like(a)
y=a+b
torch.cuda.synchronize()
torch.testing.assert_close(y.cpu(),torch.arange(16,dtype=torch.float32)+1,rtol=0,atol=0)
props=torch.cuda.get_device_properties(0)
result={'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'python':sys.executable,'torch':torch.__version__,'torch_file':torch.__file__,'hip':torch.version.hip,'physical_card':mapping['assigned_runtime_index'],'logical_device':0,'pci_bus_id':bus.value.decode(),'device_name':props.name,'total_memory_bytes':props.total_memory,'architecture':getattr(props,'gcnArchName',None),'tensor_add':{'status':'passed','elements':16,'dtype':'float32'},'hcu_kernel':{'status':'not_run'}}
(root/'reports/env').mkdir(parents=True,exist_ok=True)
(root/'reports/env/smoke.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
