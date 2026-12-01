"""Isolated direct use of the delivered Python callable, supplementary to device-only scoring."""
import argparse,json,time
from pathlib import Path

def kernel_only_guard():
 """Allow allocation/metadata in the SDK adapter; disallow host arithmetic."""
 import torch
 from torch.utils._python_dispatch import TorchDispatchMode
 class OnlyKernelAndAllocation(TorchDispatchMode):
  def __torch_dispatch__(self,func,types,args=(),kwargs=None):
   if func not in (torch.ops.aten.empty_like.default,torch.ops.aten.empty.memory_format,torch.ops.aten.as_strided.default):
    raise ValueError('candidate callable used a host tensor operation: '+str(func))
   return func(*args,**(kwargs or {}))
 return OnlyKernelAndAllocation()

def validate(source,package,task_key,block,threads):
 import torch
 from torch.utils._python_dispatch import TorchDispatchMode
 from runner.compiler import load_candidate
 from runner.task_registry import get_task_adapter
 from runner.device import verify_assigned_device
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 task=get_task_adapter(task_key).task;data=json.loads(package.read_bytes());rows=[];compiles=[];torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 module=load_candidate(source,source_root=source.parent)
 for key,case in data['cases'].items():
  shape=case['shape'];start=time.perf_counter();kernel=module.build(*shape,block=block,threads=threads);compiled=time.perf_counter()-start;count={'calls':0}
  if not callable(kernel):raise ValueError('source build did not return callable')
  out_indices=getattr(kernel,'out_idx',None)
  if out_indices not in (None,[]):raise ValueError('autoallocated out_idx violates caller-owned output ABI')
  def call(*inputs):
   out=torch.full(task.output_shape(inputs),float('nan'),dtype=getattr(torch,task.output_dtype),device=inputs[0].device)
   with kernel_only_guard():kernel(*inputs,out)
   torch.cuda.synchronize();count['calls']+=1;return out
  for seed in [1237,1291]:
   cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':seed});values=tuple(t.to('cuda') for t in cpu)
   checked=check_call(task,call,values,atol=task.atol,rtol=task.rtol);life=check_lifecycle(task,call,values,atol=task.atol,rtol=task.rtol);rows.append({'shape':shape,'seed':seed,'input_hash':tensor_hash(*cpu),'check':checked,'lifecycle':life,'actual_source_calls_cumulative':count['calls']})
  compiles.append({'shape':shape,'seconds':compiled,'out_idx':out_indices,'returned_callable':True})
 return {'task':task_key,'device':verify_assigned_device(),'rows':rows,'compiles':compiles,'passed':bool(rows) and all(r['check']['status']=='provisional_pass' and r['lifecycle']['status']=='provisional_pass' for r in rows),'execution':'original generated module.build and original returned callable with real GPU tensors and caller output; not the export proxy','host_tensor_computation':'blocked during candidate callable; only empty allocations and SDK as_strided metadata views permitted','performance_gate':False}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--block',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args();print('SOURCE_ABI_RESULT='+json.dumps(validate(a.source,a.package,a.task,a.block,a.threads)),flush=True)
