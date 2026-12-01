"""Mandatory candidate-bound independent validation for contract-source delivery."""
import json
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save
from optimization.jobs import device_slot,run_stage
from optimization.candidates import CandidateStore
from runner.task_registry import get_task_adapter

PRODUCER='agent.generation_evidence:v1'
EXTRA_SEEDS=[1237,1291]  # Evaluation-side only; never included in generation/repair prompts.

def read(p):return json.loads(Path(p).read_bytes())
def ref(p):return {'path':str(p),'sha256':digest(p)}
def checked(r):
 if not isinstance(r,dict) or set(r)!={'path','sha256'}:raise ValueError('missing bound validation reference')
 p=Path(r['path'])
 if not p.is_file() or digest(p)!=r['sha256']:raise ValueError('validation reference missing or hash changed')
 return p

def validation_profile(state):
 from agent.generation_boundaries import PROFILES
 profile=state.get('validation_profile') or read(checked(state['config']))['model'].get('generation_validation_profile','uniform_v1')
 if profile not in PROFILES:raise ValueError('unknown validation profile')
 return profile

def package_for(report,candidate):
 from optimization.device_worker import CACHE
 expected=report['device_packages'][candidate.id]
 found=[p for p in CACHE.glob('*/'+candidate.id+'.json') if digest(p)==expected]
 if not found:raise ValueError('bound evaluated device package missing')
 return found[0]

def sparse_geometry():
 return {f'1x{n}':{'key':f'1x{n}','shape':[1,n],'io':[[[1,n],'float16'],[[1,1],'float32']]} for n in (256,257)}

def sparse_run(work,package,candidate,slot,hidden=False):
 from optimization.device_worker import container,run_container
 from runner.device_package import PACKAGES
 command,bind=container(work,memory='4g');bind(ROOT/'agent',ROOT/'agent');bind(package,PACKAGES/package.name)
 args=['-m','agent.counterexample_worker','--package',str(PACKAGES/package.name)]
 if hidden:args.append('--hidden')
 log=run_container(work,command,args,120,slot);rows=[x.removeprefix('COUNTEREXAMPLE_RESULT=') for x in log.read_text().splitlines() if x.startswith('COUNTEREXAMPLE_RESULT=')]
 if len(rows)!=1:raise ValueError('missing unique device counterexample receipt')
 data={'candidate':candidate.id,'package_sha256':digest(package),'result':json.loads(rows[0])};save(work/'report.json',data);return work/'report.json',data

def ensure(work,state,adapter,candidate,report_path,report):
 from agent.generation_validation import run
 from optimization.device_worker import compile_package
 from runner.device import assigned_pci_bus_id
 profile=validation_profile(state);package=package_for(report,candidate);directory=work/'independent-validation';directory.mkdir(exist_ok=True)
 def invoke(stage,*args,run_id):
  with device_slot(wait_seconds=900) as slot:
   extra=run(stage/'additional-inputs',package,adapter.key,EXTRA_SEEDS,slot,**({'profile':profile} if profile!='uniform_v1' else {}))
   refs={'evaluation':ref(report_path),'package':ref(package),'extra':ref(stage/'additional-inputs/report.json')}
   visible=hidden=None
   if adapter.key=='reduce_sum_v1':
    sparse=compile_package(stage/'sparse-compile',candidate,{'task_key':adapter.key,'plan':state['plan']},180,slot,cases=sparse_geometry())
    vp,visible=sparse_run(stage/'visible',sparse,candidate,slot);hp,hidden=sparse_run(stage/'hidden',sparse,candidate,slot,True)
    refs.update(sparse_package=ref(sparse),visible=ref(vp),hidden=ref(hp))
  from agent.generation_boundaries import first_failure
  boundary_failure=first_failure(extra.get('boundary_rows',[]));boundary_passed=extra.get('boundary_passed',True)
  passed=(report['status']=='provisional_pass' and extra['passed'] and (visible is None or visible['result']['passed']) and (hidden is None or hidden['result']['passed']))
  result={'producer':PRODUCER,'validation_profile':profile,'candidate':candidate.id,'manifest_sha256':candidate.manifest_sha256,'task':adapter.key,'task_hash':candidate.manifest['task_hash'],'plan':state['plan'],'pci':assigned_pci_bus_id(),'source_hashes':candidate.manifest['files'],'shapes':sorted(read(package)['cases']),'references':refs,'extra_passed':extra.get('uniform_passed',extra['passed']),'visible_passed':(visible is None or visible['result']['passed']) and boundary_passed,'hidden_passed':hidden is None or hidden['result']['passed'],'visible_failure':visible['result']['first_failure'] if visible and visible['result']['first_failure'] else boundary_failure,'passed':passed,'status':'provisional_pass' if passed else 'validation_fail','hidden_feedback':'never send hidden examples or outcomes to repair selector'}
  save(stage/'report.json',result);return stage/'report.json',result
 def recover(run_id):
  p=directory/'validation-1/report.json';return (p,read(p)) if p.exists() else None
 p,data=run_stage(directory,'validation',[candidate.id,candidate.manifest_sha256,state['plan'],digest(package),profile],invoke,maximum_attempts=1,recover=recover)
 return ref(p),data

def complete_extra_pairs(rows,cases,seeds):
 expected={(tuple(r['shape']),seed) for r in cases.values() for seed in seeds}
 actual=[(tuple(r['shape']),r['seed']) for r in rows]
 return (len(actual)==len(expected) and len(set(actual))==len(actual) and set(actual)==expected
         and all(r['check']['status']=='provisional_pass' and r['lifecycle']['status']=='provisional_pass' for r in rows))


def require_delivery(state,*,independent=True):
 """Fail closed before timing/export/project optimization handoff; no implicit rerun."""
 data=read(checked(state.get('independent_validation')))
 candidate=CandidateStore().load(state['candidate'])
 from runner.device import assigned_pci_bus_id
 if (data.get('producer')!=PRODUCER or data.get('status')!='provisional_pass' or data.get('passed') is not True or data.get('candidate')!=state['candidate'] or data.get('manifest_sha256')!=state['manifest_sha256'] or data.get('manifest_sha256')!=candidate.manifest_sha256 or data.get('task')!=state['task'] or data.get('task_hash')!=candidate.manifest['task_hash'] or data.get('plan')!=state['plan'] or data.get('source_hashes')!=candidate.manifest['files'] or data.get('pci')!=state.get('validation_pci') or data['pci']!=assigned_pci_bus_id()):raise ValueError('independent validation provenance/source/device binding mismatch')
 profile=validation_profile(state)
 if data.get('validation_profile','uniform_v1')!=profile:raise ValueError('validation profile mismatch')
 refs=data['references'];package=read(checked(refs['package']));evaluation=read(checked(refs['evaluation']));extra=read(checked(refs['extra']))
 expected=sorted({'x'.join(str(r[a]) for a in get_task_adapter(state['task']).task.dimensions) for r in evaluation['inputs']['cases'].values()})
 if (sorted(package['cases'])!=expected or data['shapes']!=expected or package['manifest']!=candidate.manifest_sha256 or package['plan']!=state['plan'] or evaluation['source_candidate_id']!=candidate.id or evaluation['status']!='provisional_pass' or evaluation['device_packages'][candidate.id]!=refs['package']['sha256']):raise ValueError('independent validation missing full bound shape coverage')
 if (extra.get('candidate')!=candidate.id or extra.get('manifest')!=candidate.manifest_sha256 or extra.get('package_sha256')!=refs['package']['sha256'] or extra.get('seeds')!=EXTRA_SEEDS or extra.get('device',{}).get('pci_bus_id')!=data['pci'] or extra.get('passed') is not True):raise ValueError('additional input receipt source/package/device mismatch')
 from agent.generation_boundaries import complete as complete_boundaries
 if extra.get('profile','uniform_v1')!=profile or not complete_boundaries(extra.get('boundary_rows',[]),state['task'],profile):raise ValueError('boundary coverage incomplete, failed or wrong profile')
 if not complete_extra_pairs(extra['rows'],package['cases'],EXTRA_SEEDS):raise ValueError('additional input receipt incomplete, duplicated or failed')
 if state['task']=='reduce_sum_v1':
  sparse=read(checked(refs['sparse_package']))
  if sparse['manifest']!=candidate.manifest_sha256 or sorted(sparse['cases'])!=sorted(sparse_geometry()):raise ValueError('counterexample package binding changed')
  for key in ('visible','hidden'):
   item=read(checked(refs[key]))
   if item['candidate']!=candidate.id or item['package_sha256']!=refs['sparse_package']['sha256'] or item['result']['passed'] is not True or not item['result']['rows'] or not all(r['passed'] for r in item['result']['rows']):raise ValueError('counterexample validation failed or misbound')
 if independent:model_lineage(state)
 return data


def model_lineage(state):
 """Verify the delivered bytes against physical model receipts, including local edits."""
 if state.get('origin')!='model' or state.get('model_calls',0)<1:raise ValueError('independent delivery requires actual model origin')
 config=read(checked(state['config']))['model']
 if config.get('generation_policy')!='contract_source_v6' or config.get('enable_thinking') is not True:raise ValueError('independent delivery requires frozen contract-only thinking source policy')
 from agent.generation_contract import source_bundle,apply_edits,source_text
 attempts=state.get('attempts',[]);chain=[];current=state['candidate'];seen=set()
 while current:
  if current in seen:raise ValueError('candidate lineage cycle')
  seen.add(current);candidate=CandidateStore().load(current)
  proofs=[a for a in attempts if a.get('candidate')==current]
  if not proofs:raise ValueError('candidate has no model attempt in this lineage')
  proof=None
  for attempt in reversed(proofs):
   folder=Path(attempt['directory']);q=read(folder/'request.json');raw=read(folder/'response.json');receipt=read(folder/'request-state.json');normalized=read(folder/'normalized.json')
   if receipt.get('status')!='parsed' or receipt.get('request_sha256')!=digest(folder/'request.json') or receipt.get('response_sha256')!=digest(folder/'response.json'):raise ValueError('model dispatch receipt mismatch or not parsed')
   choice=raw['choices'][0]
   if choice.get('finish_reason')!='stop' or not raw.get('id') or raw.get('model')!=q.get('model') or q.get('model')!=config['name'] or q.get('chat_template_kwargs',{}).get('enable_thinking') is not True:raise ValueError('source has no complete thinking-on model response')
   payload=json.loads(q['messages'][-1]['content'])
   if payload.get('generation_policy')!='contract_source_v6' or any(k in payload for k in ('example','example_path','example_sha256')):raise ValueError('independent request contains kernel example or wrong source policy')
   if attempt.get('kind')=='point_patch':
    parent_id=candidate.manifest.get('parent_id')
    if not parent_id:raise ValueError('point edit missing source parent')
    parent=CandidateStore().load(parent_id);rebuilt,edit_receipt=apply_edits(parent.files[parent.manifest['entry']].decode(),json.loads(choice['message']['content']))
    if read(folder/'point-patch-receipt.json')!=edit_receipt:raise ValueError('point edit application receipt mismatch')
    bundle=source_bundle(rebuilt)
   else:
    body,transport_receipt=source_text(choice['message']['content'],config.get('generation_transport'))
    if config.get('generation_transport') and receipt.get('usage',{}).get('source_transport')!=transport_receipt:raise ValueError('source transport normalization receipt mismatch')
    bundle=source_bundle(body)
   files={x['path']:x['content'].encode() for x in bundle['files']}
   if files!=candidate.files or files!={x['path']:x['content'].encode() for x in normalized['files']}:continue
   proof={'candidate':current,'parent':candidate.manifest.get('parent_id'),'kind':attempt.get('kind','source'),'request':ref(folder/'request.json'),'response':ref(folder/'response.json'),'receipt':ref(folder/'request-state.json'),'response_id':raw['id'],'source_hashes':candidate.manifest['files'],'no_complete_kernel_example':True};break
  if proof is None:raise ValueError('delivered bytes differ from model response/rebuilt local edit')
  chain.append(proof);current=candidate.manifest.get('parent_id')
 return {'origin':'physical_model_receipts','policy':'contract_source_v6','chain':chain,'shared_first':state.get('shared_first'),'source_bytes_match':True,'manual_target_source':False}

def qualify(state,folder):
 """Correctness delivery is independent of timing. Replay cannot gain model credit."""
 data=require_delivery(state,independent=False)
 independent=state.get('origin')=='model'
 lineage=model_lineage(state) if independent else None
 result={'producer':PRODUCER,'task':state['task'],'candidate':state['candidate'],'manifest_sha256':state['manifest_sha256'],'independent_validation':state['independent_validation'],'correctness_deliverable':True,'independent_generated_deliverable':independent,'model_lineage':lineage,'timing_required_for_correctness':False}
 profile=validation_profile(state)
 path=Path(folder)/('delivery.json' if profile=='uniform_v1' else 'delivery-'+profile+'.json')
 if path.exists() and read(path)!=result:raise ValueError('existing delivery binding changed')
 if not path.exists():save(path,result)
 state.update(correctness_deliverable=True,independent_generated_deliverable=independent,deliverable=independent,delivery_receipt=ref(path))
 return result
