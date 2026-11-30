"""Post-decision T1 traces for frozen parent and selected source; excluded from model context."""
import argparse,os,json,subprocess,sys,time,shlex
from pathlib import Path
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest
from optimization.open_projection import load,verify,container_roots,admit

def worker(root,work,cid):
 import torch
 from runner.workload_measure import build_trusted
 from runner.task_registry import get_task_adapter
 from runner.profile import TraceControl
 from runner.device import verify_assigned_device
 from optimization.candidates import CandidateStore
 spec=verify(root);registered=load(root/'diagnostic-spec.json');assert registered['source_sha256']==digest(Path(__file__));assert registered['agent_sha256']==digest(root/'agent-results.json')
 os.sched_setaffinity(0,[16]);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 shape=[1,18944,3584];task=get_task_adapter('matmul_bias_silu_v1').task;item=CandidateStore().load(cid)
 with torch.no_grad():
  cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':2026});values=tuple(v.to('cuda') for v in cpu);kernel,records=build_trusted(item.directory/'source'/item.manifest['entry'],shape,spec['parent']['plan'],work/'compiled')
  for _ in range(3):kernel.return_tensor(*values)
  torch.cuda.synchronize();trace=TraceControl();trace.start('matrix04-T1')
  try:
   for _ in range(3):kernel.return_tensor(*values)
   torch.cuda.synchronize()
  finally:trace.stop()
  save(work/'capture.json',{'shape_M_N_K':shape,'dtype_inputs':'float16','dtype_output':'float16','calls':3,'warmup_calls':3,'candidate_id':cid,'device':verify_assigned_device(),'builds':records,'normal_timing':False,'selector_visible':False})

def run(root):
 from optimization.candidates import CandidateStore
 from runner.device_pool import binding_environment
 from optimization.jobs import device_slot
 from analysis.evidence_feedback import normalize_profile
 spec=verify(root);state=load(root/'agent-results.json');key=load(root/'confirmation-spec.json')['candidate_id'];jobs=[{'role':'parent','cid':spec['parent']['candidate_id']},{'role':'selected','cid':key}];path=root/'diagnostic-spec.json'
 if not path.exists():save(path,{'source_sha256':digest(Path(__file__)),'agent_sha256':digest(root/'agent-results.json'),'jobs':jobs,'shape':[1,18944,3584],'calls':3,'selector_visible':False,'frozen_unix':time.time()})
 assert load(path)['source_sha256']==digest(Path(__file__))
 env=binding_environment(load(root/'device-selection.json')['selected']);os.environ.update({k:env[k] for k in ['HLK_DEVICE_PCI','HLK_DEVICE_INDEX']})
 from optimization.isolation import container_base,IMAGE
 for job in jobs:
  work=root/'profiles_T1'/job['role'];work.mkdir(parents=True,exist_ok=True)
  if (work/'process.json').exists():continue
  if (work/'intent.json').exists():raise ValueError('unresolved trace intent')
  save(work/'intent.json',job)
  command,bind=container_base(work,memory='16g')
  for name in container_roots(spec):bind(ROOT/name,ROOT/name)
  bind(root,root);bind(work,work,readonly=False);candidate=CandidateStore().load(job['cid']);bind(candidate.directory,candidate.directory)
  args=['/opt/dtk/bin/hipprof','--hip-trace','--hiptx-trace','--trace-args','--trace-off','-o',str(work/'trace'),'-d','/jit/trace',sys.executable,'-m','optimization.matrix_shape_profile',str(root),'--worker','--work',str(work),'--cid',job['cid']]
  boot='source env/activate.sh\nexport HIP_VISIBLE_DEVICES=0 TMPDIR=/jit TILELANG_TMP_DIR=/jit/tilelang TILELANG_CACHE_DIR=/tmp/tilelang TVM_FFI_CACHE_DIR=/tmp/tvm TILELANG_DISABLE_CACHE=1\nmkdir -p /jit/tilelang\nexec '
  argv=[*command,'--cpuset-cpus=16','--entrypoint','/usr/bin/bash',IMAGE,'-c',boot+shlex.join(args)]
  with device_slot(ROOT/'results/source_optimization'/('.card-'+spec['pci'].replace(':','_')+'.lock'),wait_seconds=600):
   admit(root,work);process=run_command(argv,work/'process.log',timeout_seconds=120,output_limit_bytes=8*2**20,env=env)
  save(work/'process.json',{**process,'argv':argv})
  if process['status']!='passed':raise RuntimeError('post-decision trace failed')
  raw=load(work/'trace.json');save(work/'analysis.json',{'source_sha256':digest(work/'trace.json'),'structured':normalize_profile(raw),'capture':load(work/'capture.json')})
  print('T1 profile',job['role'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--work',type=Path);p.add_argument('--cid');a=p.parse_args()
 if a.worker:worker(a.root,a.work,a.cid)
 else:run(a.root)
