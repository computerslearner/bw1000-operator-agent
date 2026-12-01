"""Bounded reliability trials through the normal generation/repair entry, no preset source."""
import argparse,json,sys,os,time,subprocess,traceback
from pathlib import Path
from runner.contract import ROOT,report_run_id
from runner.process import save,run_command
from runner.observation import digest

def load(p):return json.loads(Path(p).read_bytes())
PROTOCOLS={'pilot':'protocol.json','validation':'protocol.json','v2-pilot':'revision2-protocol.json','v2-validation':'revision2-protocol.json','v3-pilot':'revision3-protocol.json','v3-validation':'revision3-protocol.json','fallback-validation':'fallback-protocol.json'}
def sources():
 return ['agent/generation.py','agent/generation_flow.py','agent/generation_feedback.py','agent/python_module.py',
 'agent/model_backends.py','agent/generation_validation.py','docs/hcu_generation_api.md','configs/source_generation.json',
 'optimization/generation_reliability.py']

def run_trial(root,phase,job):
 from runner.device import verify_assigned_device
 from runner.device_pool import MASKS,scan,choose
 from agent import generation
 from agent.generation_validation import run as extra_run
 from optimization.jobs import device_slot
 work=root/phase/job['key'];device=verify_assigned_device();assert device['pci_bus_id']==load(root/'protocol.json')['pci']
 selected=load(root/'device-selection.json')['selected']
 # Admission is observed immediately before each trial; measurements use same PCI.
 env={k:v for k,v in os.environ.items() if k not in MASKS}
 devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env=env,text=True))
 with device_slot(wait_seconds=900):
  rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
 save(work/'device-admission.json',{'observations':rows,'required_pci':selected['pci_bus_id']})
 config=load(ROOT/'configs/source_generation.json');config['model']['seed']=job['seed'];config['model']['generation_check_only']=True;config['model'].update(job.get('model_overrides',{}))
 if not job.get('thinking',True):
  config['model'].update(enable_thinking=False,max_tokens=12288);config['model'].pop('thinking_token_budget',None)
 save(work/'model-config.json',config)
 state_path=work/'trial.json'
 if state_path.exists():raise ValueError('trial already allocated; inspect outcome rather than duplicate')
 state=generation.prepare(job['task'],run_id=job['run_id'],config_path=work/'model-config.json')
 result={'job':job,'phase':phase,'device':device,'generation_id':state['id'],'status':'running','started_unix':time.time(),'extra':None}
 save(state_path,result)
 try:
  for attempt in range(3):
   try:
    state=generation.resume(state['id']) if attempt==0 else generation.repair(state['id'],budget=3)
   except Exception:
    state=load(generation.RUNS/state['id']/'generation.json')
   result['generation_status']=state['status'];result['model_calls']=state['model_calls'];save(state_path,result)
   if state['status'] in ('provisional_pass','model_result_unknown','planning_failed') or state['model_calls']>=3:break
  result['generation_state']=state
  if state['status']=='provisional_pass':
   report=load(Path(state['evaluation']));candidate=state['candidate'];package=ROOT/'results/source_optimization/device_packages'
   # Bind the exact package used by the already completed isolated evaluation.
   expected=report['device_packages'][candidate]
   found=[p for p in package.rglob(candidate+'.json') if digest(p)==expected]
   if not found:raise ValueError('evaluated device package missing')
   with device_slot(wait_seconds=900) as slot:
    result['extra']=extra_run(work/'additional-inputs',found[0],job['task'],job.get('extra_seeds',[811,991]),slot)
   result['package']={'file':str(found[0]),'sha256':expected};result['evaluation']={'file':state['evaluation'],'sha256':state['evaluation_sha256']}
  result['passed']=state['status']=='provisional_pass' and result['extra'] is not None and result['extra']['passed']
  result['status']='completed'
 except Exception:result.update(status='failed',passed=False,error=traceback.format_exc());raise
 finally:
  result['finished_unix']=time.time();save(state_path,result)
 print('GENERATION',phase,job['key'],state['status'],state['model_calls'],'extra',result.get('passed'),flush=True)

def run(root,phase):
 from runner.device_pool import binding_environment
 spec=load(root/PROTOCOLS[phase]);frozen=load(root/(phase+'-freeze.json'))
 for n,sha in frozen['source_hashes'].items():assert digest(ROOT/n)==sha,n
 assert frozen['protocol_sha256']==digest(root/PROTOCOLS[phase])
 selected=load(root/'device-selection.json')['selected'];env=binding_environment(selected)
 env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 jobs=spec['pilot_jobs'] if phase.endswith('pilot') else spec['validation_jobs']
 def dispatch(job):
  work=root/phase/job['key'];work.mkdir(parents=True,exist_ok=True)
  if (work/'process.json').exists():return
  if (work/'intent.json').exists():raise ValueError('unknown outstanding trial process; inspect before retry')
  save(work/'intent.json',{'job':job,'source_freeze_sha256':digest(root/(phase+'-freeze.json')),'unix':time.time()})
  command=[sys.executable,'-m','optimization.generation_reliability',str(root),phase,'--worker',job['key']]
  process=run_command(command,work/'process.log',timeout_seconds=spec.get('budgets',{}).get('trial_worker_seconds',2400),output_limit_bytes=8*2**20,env=env)
  save(work/'process.json',{**process,'command':command})
  print(job['key'],process['status'],flush=True)
  if process['status']!='passed':raise RuntimeError('trial process failed: '+job['key'])
 if phase.endswith('pilot'):
  for job in jobs:dispatch(job)
 else:
  # Only two independent requests in flight. Every device phase and admission scan is locked.
  from concurrent.futures import ThreadPoolExecutor
  with ThreadPoolExecutor(max_workers=2) as pool:
   for begin in range(0,len(jobs),2):
    futures=[pool.submit(dispatch,job) for job in jobs[begin:begin+2]]
    for future in futures:future.result()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=list(PROTOCOLS));p.add_argument('--worker');a=p.parse_args();root=a.root.resolve()
 if a.worker:
  jobs=load(root/PROTOCOLS[a.phase])['pilot_jobs' if a.phase.endswith('pilot') else 'validation_jobs'];run_trial(root,a.phase,next(j for j in jobs if j['key']==a.worker))
 else:run(root,a.phase)
