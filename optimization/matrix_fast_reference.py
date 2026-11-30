"""Post-decision fresh T1 legal FP16-output library reference, without exposing results to Agent."""
import argparse,os,sys,time,shlex
from pathlib import Path
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest
from optimization.open_projection import verify,load,container_roots,admit

def worker(root,work,cid):
 import torch
 from runner.workload_measure import build_trusted,normal_pair,gemm_witness
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle
 from runner.workload_protocol import noise_gate
 from runner.device import verify_assigned_device
 from optimization.candidates import CandidateStore
 assert load(root/'fast-reference-spec.json')['source_sha256']==digest(Path(__file__))
 spec=verify(root);device=verify_assigned_device();assert device['pci_bus_id']==spec['pci'];torch.set_num_threads(1);os.sched_setaffinity(0,[16]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 shape=[1,18944,3584];task=get_task_adapter('matmul_bias_silu_v1').task;item=CandidateStore().load(cid)
 with torch.no_grad():
  kernel,records=build_trusted(item.directory/'source'/item.manifest['entry'],shape,spec['parent']['plan'],work/'compiled')
  def fast(a,b,bias):
   c=torch.mm(a,b);d=(c.float()+bias.float()).half()
   return torch.nn.functional.silu(d.float()).half()
  checks=[];values=None
  for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
   cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed});args=tuple(v.to('cuda') for v in cpu)
   for name,fn in [('fast_fp16_library',fast),('selected',kernel.return_tensor)]:
    checks.append({'arm':name,'pattern':pattern,'seed':seed,**check_call(task,fn,args,atol=task.atol,rtol=task.rtol)})
    if seed==2026:checks.append({'arm':name,'lifecycle':True,**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
   if seed==2026:values=args
  rounding=gemm_witness(shape,{'fast_fp16_library':fast,'selected':kernel.return_tensor},task.reference.reference)
  a=torch.ones((1,4096),device='cuda',dtype=torch.float16);b=torch.full((4096,16),1/16,device='cuda',dtype=torch.float16);b[0,:]=2048;raw=torch.mm(a,b);torch.cuda.synchronize();accumulation={'observed':raw[0,0].item(),'FP32_then_FP16':2304.,'FP16_step_control':2048.,'passed':bool(torch.all(raw==2304.))}
  correct=all(c['status']=='provisional_pass' for c in checks) and all(i['exact_pass'] for r in rounding.values() for i in r['implementations'].values()) and accumulation['passed'];report={'device':device,'shape':shape,'candidate_id':cid,'checks':checks,'rounding':rounding,'accumulation_witness':accumulation,'correctness':correct,'selector_visible':False,'purpose':'stronger known legalT1 reference, no source/action selection revision'}
  if correct:
   base=lambda:fast(*values);selected=lambda:kernel.return_tensor(*values);windows=[]
   for i in range(2):
    controls=[normal_pair(base,base) for _ in range(2)];windows.append({'controls':controls,'gate':noise_gate(controls)})
    if windows[-1]['gate']['passed']:break
   report.update(windows=windows,timing=normal_pair(base,selected));report['qualified']=windows[-1]['gate']['passed'] and report['timing']['stable']
  save(work/'report.json',report)

def run(root):
 from runner.device_pool import binding_environment
 from optimization.jobs import device_slot
 from optimization.candidates import CandidateStore
 root=root.resolve();spec=verify(root);key=load(root/'confirmation-spec.json')['candidate_id'];p=root/'fast-reference-spec.json'
 if not p.exists():save(p,{'source_sha256':digest(Path(__file__)),'agent_sha256':digest(root/'agent-results.json'),'candidate_id':key,'shape':[1,18944,3584],'repeats':2,'rationale':'prior evidence already contains faster legalFP16T1 mature path; measure fresh before calling a fixed-parent improvement globally stronger','no_model_exposure':True,'frozen_unix':time.time()})
 env=binding_environment(load(root/'device-selection.json')['selected']);os.environ.update({k:env[k] for k in ['HLK_DEVICE_PCI','HLK_DEVICE_INDEX']})
 from optimization.isolation import container_base,IMAGE
 for i in [1,2]:
  work=root/'fast-reference'/str(i);work.mkdir(parents=True,exist_ok=True)
  if (work/'process.json').exists():continue
  if (work/'intent.json').exists():raise ValueError('unresolved strong-reference dispatch')
  save(work/'intent.json',{'repeat':i,'candidate_id':key})
  command,bind=container_base(work,memory='16g')
  for name in container_roots(spec):bind(ROOT/name,ROOT/name)
  bind(root,root);bind(work,work,readonly=False);candidate=CandidateStore().load(key);bind(candidate.directory,candidate.directory)
  args=[sys.executable,'-m','optimization.matrix_fast_reference',str(root),'--worker','--work',str(work),'--cid',key]
  boot='source env/activate.sh\nexport HIP_VISIBLE_DEVICES=0 TMPDIR=/jit TILELANG_TMP_DIR=/jit/tilelang TILELANG_CACHE_DIR=/tmp/tilelang TVM_FFI_CACHE_DIR=/tmp/tvm TILELANG_DISABLE_CACHE=1\nmkdir -p /jit/tilelang\nexec '
  with device_slot(ROOT/'results/source_optimization'/('.card-'+spec['pci'].replace(':','_')+'.lock'),wait_seconds=600):
   admit(root,work);result=run_command([*command,'--cpuset-cpus=16','--entrypoint','/usr/bin/bash',IMAGE,'-c',boot+shlex.join(args)],work/'process.log',timeout_seconds=180,output_limit_bytes=8*2**20,env=env)
  save(work/'process.json',result)
  if result['status']!='passed':raise RuntimeError('strong-reference process failed')
  print('strongT1',i,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--work',type=Path);p.add_argument('--cid');a=p.parse_args()
 if a.worker:worker(a.root,a.work,a.cid)
 else:run(a.root)
