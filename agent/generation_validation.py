"""Evaluate additional unexposed inputs using only an already exported device graph."""
import argparse,json
from pathlib import Path
from agent.generation_boundaries import PROFILES

def validate(package,task_key,seeds,profile="uniform_v1"):
 import torch
 from runner.device import verify_assigned_device
 from runner.device_package import LaunchGraph
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 from runner.observation import digest
 task=get_task_adapter(task_key).task;data=json.loads(package.read_bytes());rows=[];device=verify_assigned_device()
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 with torch.no_grad():
  for key,item in data['cases'].items():
   shape=item['shape'];graph=LaunchGraph(item['graph'],item['io']);counter={'calls':0,'device_launches':0}
   def call(*inputs):
    output=torch.full(task.output_shape(inputs),float('nan'),dtype=getattr(torch,task.output_dtype),device=inputs[0].device)
    graph(*inputs,output);counter['calls']+=1;counter['device_launches']+=len(item['graph']['calls']);return output
   for seed in seeds:
    cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':seed})
    values=tuple(t.to('cuda') for t in cpu)
    check=check_call(task,call,values,atol=task.atol,rtol=task.rtol)
    life=check_lifecycle(task,call,values,atol=task.atol,rtol=task.rtol)
    rows.append({'shape':shape,'seed':seed,'input_hash':tensor_hash(*cpu),'check':check,'lifecycle':life,'runtime_cumulative':dict(counter)})
 from agent.generation_boundaries import run as boundaries,complete
 boundary_rows=boundaries(data,task,task_key,profile);uniform_passed=bool(rows) and all(x['check']['status']=='provisional_pass' and x['lifecycle']['status']=='provisional_pass' for x in rows);boundary_passed=complete(boundary_rows,task_key,profile)
 return {'candidate':package.stem,'manifest':data['manifest'],'package_sha256':digest(package),'device':device,
  'seeds':seeds,'rows':rows,'profile':profile,'boundary_rows':boundary_rows,'uniform_passed':uniform_passed,'boundary_passed':boundary_passed,'passed':uniform_passed and boundary_passed,
  'execution':'actual hipModuleLaunchKernel via exported model deviceobjects; no modelPython or referencefallback in candidate arm','timing':False}

def run(work,package,task_key,seeds,slot,*,profile="uniform_v1"):
 from optimization.device_worker import container,run_container
 from runner.contract import ROOT
 from runner.device_package import PACKAGES
 from runner.process import save
 command,bind=container(work,memory='4g')
 for name in ['agent','tasks/task_catalog.json','tasks/'+task_key]:bind(ROOT/name,ROOT/name)
 bind(package,PACKAGES/package.name)
 log=run_container(work,command,['-m','agent.generation_validation','--package',str(PACKAGES/package.name),'--task',task_key,'--seeds',*map(str,seeds),'--profile',profile],240,slot)
 lines=[x.removeprefix('GENERATION_INPUT_VALIDATION=') for x in log.read_text().splitlines() if x.startswith('GENERATION_INPUT_VALIDATION=')]
 if len(lines)!=1:raise ValueError('missing unique additional-input validation receipt')
 report=json.loads(lines[0]);save(work/'report.json',report);return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--profile',default='uniform_v1',choices=PROFILES);a=p.parse_args()
 print('GENERATION_INPUT_VALIDATION='+json.dumps(validate(a.package,a.task,a.seeds,a.profile)),flush=True)
