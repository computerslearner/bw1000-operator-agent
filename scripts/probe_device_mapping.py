import ctypes, json, os
from pathlib import Path
assert not any(os.environ.get(k) for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')), 'Run this metadata probe in an unmasked shell before activating the project environment.'
lib=ctypes.CDLL('/opt/dtk/hip/lib/libamdhip64.so')
lib.hipGetDeviceCount.argtypes=[ctypes.POINTER(ctypes.c_int)]
lib.hipGetDeviceCount.restype=ctypes.c_int
lib.hipDeviceGetPCIBusId.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
lib.hipDeviceGetPCIBusId.restype=ctypes.c_int
n=ctypes.c_int()
rc=lib.hipGetDeviceCount(ctypes.byref(n))
if rc: raise RuntimeError(f'hipGetDeviceCount returned {rc}')
rows=[]
for i in range(n.value):
 b=ctypes.create_string_buffer(64)
 rc=lib.hipDeviceGetPCIBusId(b,len(b),i)
 if rc: raise RuntimeError(f'hipDeviceGetPCIBusId({i}) returned {rc}')
 rows.append({'runtime_index':i,'pci_bus_id':b.value.decode()})
result={'count':n.value,'devices':rows,'assigned_pci_bus_id':'0000:b8:00.0'}
matching=[r['runtime_index'] for r in rows if r['pci_bus_id'].lower()=='0000:b8:00.0']
assert len(matching)==1,matching
result['assigned_runtime_index']=matching[0]
print(json.dumps(result,indent=2))
(Path(__file__).resolve().parents[1] / 'env/device_mapping.json').write_text(json.dumps(result,indent=2)+'\n')
