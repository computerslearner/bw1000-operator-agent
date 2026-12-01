"""Appendix J: shared first response, bounded whole-source/local-edit repair, then delivery."""
import argparse,json,os,sys,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save,run_command

def read(p):return json.loads(Path(p).read_bytes())
def check_freeze(root):
 freeze=read(root/'freeze.json')
 if digest(root/'protocol.json')!=freeze['protocol_sha256']:raise ValueError('study protocol changed')
 for n,h in freeze['source_hashes'].items():
  if digest(ROOT/n)!=h:raise ValueError('frozen study source changed: '+n)

def admission(root,work):
 from runner.device_pool import MASKS,scan,choose
 from optimization.jobs import device_slot
 selected=read(root/'device-selection.json')['selected'];env={k:v for k,v in os.environ.items() if k not in MASKS};devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env=env,text=True))
 with device_slot(wait_seconds=900):
  observations=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in observations],min_free_bytes=8*2**30,max_busy=10)
 save(work/'device-admission.json',{'observations':observations,'selected_pci':selected['pci_bus_id']})

def state_after(call,run_id):
 from agent import generation
 try:call()
 except Exception:
  state=read(generation.RUNS/run_id/'generation.json')
  if state['status'] in ('running','awaiting_model','replay_ready'):raise
  return state
 return read(generation.RUNS/run_id/'generation.json')

def visible_pass(state):
 if not state.get('evaluation'):return False
 report=read(state['evaluation'])
 if report['status']!='provisional_pass':return False
 if state.get('independent_validation'):
  value=read(state['independent_validation']['path']);return value['visible_passed']
 return False

def finish(state):
 from agent import generation
 while state['status'] not in ('provisional_pass','model_result_unknown','heldout_fail','planning_failed') and state['model_calls']<3:
  before=state['model_calls'];state=state_after(lambda:generation.repair(state['id'],budget=3),state['id'])
  if state['model_calls']==before:raise RuntimeError('repair did not progress; no blind redispatch')
 if state['status']=='provisional_pass':
  receipt=generation.deliver(state['id']);state=read(generation.RUNS/state['id']/'generation.json');assert state['independent_generated_deliverable'] and state['correctness_deliverable'];state['verified_delivery_receipt']=receipt
 return state

def paired(root,key):
 from agent import generation
 from agent.generation_fork import fork
 check_freeze(root);spec=read(root/'protocol.json');job=next(j for j in spec['pilot_jobs'] if j['key']==key);work=root/'pilot'/key;admission(root,work)
 result={'key':key,'job':job,'status':'running','started_unix':time.time(),'first':None,'arms':{}};save(work/'trial.json',result)
 first=generation.prepare(job['task'],run_id=job['first_id'],config_path=work/'first-config.json');first=state_after(lambda:generation.resume(first['id']),first['id']);result['first']=first;save(work/'trial.json',result)
 if first['status'] in ('provisional_pass','model_result_unknown','heldout_fail'):
  for arm in job['order']:result['arms'][arm]={'state':first,'shared_first_terminal':True,'new_physical_calls':0,'visible_pass':visible_pass(first),'passed':bool(first.get('independent_generated_deliverable'))}
 else:
  # Both forks bind the unchanged same physical first state before either arm repairs it.
  branches={a:fork(first['id'],work/(a+'-config.json'),job['branch_ids'][a]) for a in ('A','B')}
  for arm in job['order']:
   state=finish(branches[arm]);result['arms'][arm]={'state':state,'shared_first_terminal':False,'new_physical_calls':state['model_calls']-1,'visible_pass':visible_pass(state),'passed':bool(state.get('independent_generated_deliverable'))};save(work/'trial.json',result)
 result.update(status='completed',finished_unix=time.time());save(work/'trial.json',result);print('PAIR',key,first['status'],{a:r['passed'] for a,r in result['arms'].items()},flush=True)

def delivery(root,key):
 from agent import generation
 check_freeze(root);spec=read(root/'protocol.json');job=next(j for j in spec['delivery_jobs'] if j['key']==key);work=root/'delivery-trials'/key;admission(root,work)
 result={'job':job,'status':'running','started_unix':time.time()};save(work/'trial.json',result)
 state=generation.prepare(job['task'],run_id=job['run_id'],config_path=work/'model-config.json');state=state_after(lambda:generation.resume(state['id']),state['id']);state=finish(state);result.update(status='completed',state=state,passed=bool(state.get('independent_generated_deliverable')),visible_pass=visible_pass(state),finished_unix=time.time());save(work/'trial.json',result);print('DELIVERY',key,state['status'],state['model_calls'],flush=True)

def run_process(root,phase,key):
 work=root/phase/key;work.mkdir(parents=True,exist_ok=True)
 if (work/'process.json').exists():
  if read(work/'process.json')['status']!='passed':raise RuntimeError('known prior infrastructure failure; inspect before resume')
  return
 if (work/'intent.json').exists():raise RuntimeError('unknown outstanding intent, not redispatched: '+key)
 save(work/'intent.json',{'unix':time.time(),'phase':phase,'key':key,'freeze_sha256':digest(root/'freeze.json')})
 env=__import__('runner.device_pool',fromlist=['binding_environment']).binding_environment(read(root/'device-selection.json')['selected']);env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 args=[sys.executable,'-m','optimization.generation_contract_study',str(root),'--worker',phase,'--key',key];result=run_command(args,work/'process.log',timeout_seconds=7200,output_limit_bytes=16*2**20,env=env);save(work/'process.json',result)
 if result['status']!='passed':raise RuntimeError('infrastructure failure '+phase+'/'+key)

def pool(root):
 successes={}
 for f in (root/'pilot').glob('*/trial.json'):
  trial=read(f)
  if trial['status']!='completed':continue
  for arm,info in trial['arms'].items():
   if info['passed']:successes.setdefault(trial['job']['task'],[]).append(info['state'])
 for f in (root/'delivery-trials').glob('*/trial.json'):
  trial=read(f)
  if trial.get('passed'):successes.setdefault(trial['job']['task'],[]).append(trial['state'])
 return successes

def decision(root):
 rows=[read(f) for f in (root/'pilot').glob('*/trial.json')];effective=[r for r in rows if not visible_pass(r['first']) and r['first'].get('candidate') and r['first']['status'] not in ('model_result_unknown','heldout_fail')];a=sum(r['arms']['A']['visible_pass'] for r in effective);b=sum(r['arms']['B']['visible_pass'] for r in effective)
 no_regression=all(sum(r['arms']['B']['visible_pass'] for r in effective if r['job']['task']==task)>=sum(r['arms']['A']['visible_pass'] for r in effective if r['job']['task']==task) for task in read(root/'protocol.json')['hard_tasks']);patch_fail=sum(1 for r in rows for s in [r['arms'].get('B',{}).get('state',{})] for t in s.get('attempts',[]) if t.get('kind')=='point_patch' and t.get('stage')=='generate' and t.get('status')!='provisional_pass');calls={arm:sum(r['arms'][arm]['state']['model_calls']-1 for r in effective) for arm in ('A','B')};chosen='localized_v1' if len(effective)>=4 and b>=a+2 and no_regression and patch_fail<=1 and calls['B']<=calls['A'] else 'rewrite'
 data={'effective_visible_failure_pairs':len(effective),'A_visible_repaired':a,'B_visible_repaired':b,'no_task_regression':no_regression,'B_patch_mismatches_or_format_failures':patch_fail,'repair_logical_calls':calls,'preferred':chosen,'hidden_labels_read_by_selector':False,'criteria':'visible original contract and visible one-hot only; >=4 failure pairs, B gain>=2, no task regression, <=1 patch invalid, no more calls; ties/unresolved retain rewrite'};save(root/'repair-decision.json',data);return chosen

def export_sources(root):
 from agent.generation_evidence import require_delivery
 from optimization.candidates import CandidateStore
 successes=pool(root);out=[]
 for task,states in successes.items():
  unique={s['id']:s for s in states};s=sorted(unique.values(),key=lambda x:(x['model_calls'],x['id']))[0];require_delivery(s);candidate=CandidateStore().load(s['candidate']);folder=root/'deliverables'/task;folder.mkdir(parents=True,exist_ok=True)
  for name,data in candidate.files.items():
   target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():assert target.read_bytes()==data
   else:target.write_bytes(data)
  row={'task':task,'run_id':s['id'],'candidate':candidate.id,'manifest_sha256':candidate.manifest_sha256,'entry':str(folder/candidate.manifest['entry']),'files':candidate.manifest['files'],'validation':s['independent_validation'],'delivery':s['delivery_receipt'],'model_calls_logical':s['model_calls'],'editable_copy':True,'timing_gate':False};save(folder/'receipt.json',row);out.append(row)
 save(root/'deliverables.json',{'operators':out,'count':len(out),'only_this_batch_independent_models':True,'performance_gate':False});return out

def run(root):
 check_freeze(root)
 from runner.device_pool import MASKS,binding_environment
 bound=binding_environment(read(root/'device-selection.json')['selected'])
 for name in MASKS:os.environ.pop(name,None)
 os.environ.update(bound)
 spec=read(root/'protocol.json')
 for start in range(0,len(spec['pilot_jobs']),2):
  with ThreadPoolExecutor(max_workers=2) as pool_exec:
   futures=[pool_exec.submit(run_process,root,'pilot',job['key']) for job in spec['pilot_jobs'][start:start+2]]
   for f in futures:f.result()
 chosen=decision(root);export_sources(root);calls=sum(read(f)['state']['model_calls'] for f in (root/'delivery-trials').glob('*/trial.json') if read(f).get('status')=='completed')
 for job in spec['delivery_jobs']:
  if job['task'] in pool(root):continue
  work=root/'delivery-trials'/job['key']
  if (work/'process.json').exists():continue
  if calls+3>spec['budgets']['delivery_physical_ceiling']:break
  work.mkdir(parents=True,exist_ok=True);cfg=read(ROOT/'configs/source_generation_contract.json');cfg['model'].update(seed=job['seed'],generation_check_only=True,generation_repair=chosen);save(work/'model-config.json',cfg)
  run_process(root,'delivery-trials',job['key']);trial=read(work/'trial.json');calls+=trial['state']['model_calls'];export_sources(root)
 export_sources(root);save(root/'batch-completed.json',{'completed_unix':time.time(),'preferred_repair':chosen,'delivery_phase_logical_calls':calls,'operators':len(pool(root)),'main_models_finished':True});print('CONTRACT_STUDY_COMPLETED',len(pool(root)),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--worker',choices=['pilot','delivery-trials']);p.add_argument('--key');a=p.parse_args()
 if a.worker=='pilot':paired(a.root,a.key)
 elif a.worker:delivery(a.root,a.key)
 else:run(a.root)
