"""Mandatory candidate-bound independent validation for contract-source delivery."""
import json, os
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest, evidence_path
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
 p=evidence_path(r['path'])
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
 package_arg = str(package) if os.environ.get("HLK_ISOLATION_MODE") == "host" else str(PACKAGES/package.name)
 args=['-m','agent.counterexample_worker','--package',package_arg]
 if hidden:args.append('--hidden')
 log=run_container(work,command,args,120,slot);rows=[x.removeprefix('COUNTEREXAMPLE_RESULT=') for x in log.read_text().splitlines() if x.startswith('COUNTEREXAMPLE_RESULT=')]
 if len(rows)!=1:raise ValueError('missing unique device counterexample receipt')
 data={'candidate':candidate.id,'package_sha256':digest(package),'result':json.loads(rows[0])};save(work/'report.json',data);return work/'report.json',data

def direct_bindings(state, candidate, package_ref):
    return {"run_id": state["id"], "candidate": candidate.id,
            "manifest_sha256": candidate.manifest_sha256, "source_hashes": candidate.manifest["files"],
            "task": state["task"], "plan": state["plan"], "package_sha256": package_ref["sha256"]}


def verify_direct_receipt(state, candidate, refs, package, extra):
    from agent.generation_abi_validation import source_observations, verify_observations

    receipt = read(checked(refs.get("direct_source")))
    expected = direct_bindings(state, candidate, refs["package"])
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("direct source receipt differs from the generation run")
    observations = source_observations(checked(receipt["log"]), state["task"])
    if receipt.get("passed") is not True or not verify_observations(observations, extra, package):
        raise ValueError("direct source failed its correctness contract")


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
  projection_option=read(checked(state["config"]))["model"].get("generation_public_projection") if state.get("config") else None
  suite=read(checked(state["config"])).get("joint_projection") if state.get("config") else None
  if suite is not None and projection_option is None:
   raise ValueError("joint projection requires a bound public projection")
  if passed and projection_option is not None:
   from agent import generation_projection
   if suite is None:
    projection_ref,observation=generation_projection.check(stage/"public-projection",state,candidate,projection_option)
   else:
    from agent import generation_joint_projection
    projection_ref,observation=generation_joint_projection.check(stage/"public-projection",state,candidate,suite,projection_option)
   refs["public_projection"]=projection_ref
   if not observation["passed"]:
    boundary_passed=False
    boundary_failure=generation_projection.feedback(observation,projection_option["mode"])
    passed=False
  if passed and state.get('requires_direct_source'):
   from agent.generation_abi_validation import original_call, verify_observations
   with device_slot(wait_seconds=900) as slot:
    log, observed = original_call(stage/'direct-source', state, candidate, package, slot)
   passed = verify_observations(observed, extra, read(package))
   direct = direct_bindings(state, candidate, refs['package'])
   direct.update(passed=passed, log=ref(log))
   target = stage/'direct-source/report.json'
   save(target, direct)
   refs['direct_source'] = ref(target)
  result={'producer':PRODUCER,'validation_profile':profile,'candidate':candidate.id,'manifest_sha256':candidate.manifest_sha256,'task':adapter.key,'task_hash':candidate.manifest['task_hash'],'plan':state['plan'],'pci':assigned_pci_bus_id(),'source_hashes':candidate.manifest['files'],'shapes':sorted(read(package)['cases']),'references':refs,'extra_passed':extra.get('uniform_passed',extra['passed']),'visible_passed':(visible is None or visible['result']['passed']) and boundary_passed,'hidden_passed':hidden is None or hidden['result']['passed'],'visible_failure':visible['result']['first_failure'] if visible and visible['result']['first_failure'] else boundary_failure,'passed':passed,'status':'provisional_pass' if passed else 'validation_fail','hidden_feedback':'never send hidden examples or outcomes to repair selector'}
  save(stage/'report.json',result);return stage/'report.json',result
 def recover(run_id):
  p=directory/'validation-1/report.json';return (p,read(p)) if p.exists() else None
 arguments=[candidate.id,candidate.manifest_sha256,state['plan'],digest(package),profile]
 if state.get('requires_direct_source'):arguments.append('direct_source_v1')
 if state.get("config") and (suite := read(checked(state["config"])).get("joint_projection")) is not None:
  arguments.append({"joint_projection":suite,"config":state["config"]["sha256"]})
 p,data=run_stage(directory,'validation',arguments,invoke,maximum_attempts=1,recover=recover)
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
 if state.get('requires_direct_source') or 'direct_source' in refs:
  verify_direct_receipt(state,candidate,refs,package,extra)
 if state.get("config"):
  option=read(checked(state["config"]))["model"].get("generation_public_projection")
  if option is not None:
   suite=read(checked(state["config"])).get("joint_projection")
   if suite is None:
    from agent.generation_projection import verify
    verify(refs.get("public_projection"),state,candidate,option)
   else:
    from agent.generation_joint_projection import verify
    verify(refs.get("public_projection"),state,candidate,suite,option)
 if independent:model_lineage(state)
 return data


def model_lineage(state):
 """Verify the delivered bytes against physical model receipts, including local edits."""
 if state.get('origin')!='model' or state.get('model_calls',0)<1:raise ValueError('independent delivery requires actual model origin')
 config=read(checked(state['config']))['model']
 if config.get('generation_policy')!='contract_source_v6' or config.get('enable_thinking') is not True:raise ValueError('independent delivery requires frozen contract-only thinking source policy')
 from agent.generation_contract import source_bundle,source_text
 attempts=state.get('attempts',[]);chain=[];current=state['candidate'];seen=set()
 while current:
  if current in seen:raise ValueError('candidate lineage cycle')
  seen.add(current);candidate=CandidateStore().load(current)
  proofs=[a for a in attempts if a.get('candidate')==current]
  if not proofs:raise ValueError('candidate has no model attempt in this lineage')
  proof=None
  for attempt in reversed(proofs):
   folder=evidence_path(attempt['directory']);q=read(folder/'request.json');raw=read(folder/'response.json');receipt=read(folder/'request-state.json');normalized=read(folder/'normalized.json')
   if receipt.get('status')!='parsed' or receipt.get('request_sha256')!=digest(folder/'request.json') or receipt.get('response_sha256')!=digest(folder/'response.json'):raise ValueError('model dispatch receipt mismatch or not parsed')
   if isinstance(raw.get('choices'), list) and raw['choices']:
    choice=raw['choices'][0]
    finish_reason=choice.get('finish_reason')
    message=choice.get('message') or {}
    content=message.get('content')
   elif raw.get('status') == 'completed' and isinstance(raw.get('output'), list):
    parts=[part for item in raw['output'] if item.get('type') == 'message' for part in item.get('content', [])]
    if not parts or any(part.get('type') != 'output_text' for part in parts):
     raise ValueError('Responses response has no complete output text')
    finish_reason='stop'
    content=''.join(part['text'] for part in parts)
    message={'content':content}
    choice={'finish_reason':finish_reason,'message':message}
   else:
    raise ValueError('model response has no supported completion payload')
   thinking = q.get('chat_template_kwargs',{}).get('enable_thinking') is True
   thinking = thinking or q.get('reasoning',{}).get('effort') == config.get('reasoning_effort')
   if (finish_reason!='stop' or not raw.get('id') or raw.get('model')!=q.get('model')
       or q.get('model')!=config['name'] or not thinking):
    raise ValueError('source has no complete thinking-on model response')
   request_input=q.get('messages', [{}])[-1].get('content') if q.get('messages') else q.get('input')
   if isinstance(request_input, str) and request_input.startswith('Return JSON only.\n'):
    request_input=request_input[len('Return JSON only.\n'):]
   payload=json.loads(request_input)
   if payload.get('generation_policy')!='contract_source_v6' or any(k in payload for k in ('example','example_path','example_sha256')):raise ValueError('independent request contains kernel example or wrong source policy')
   if attempt.get('kind')=='projection_fragment':
    from agent.projection_fragment import FragmentAdvisor, MODE, sha
    from agent.projection_fragment_probe import verify
    parent=CandidateStore().load(candidate.manifest['parent_id'])
    source=parent.files[parent.manifest['entry']].decode()
    advisor=FragmentAdvisor(config,source)
    if (payload.get('parent_source_sha256')!=sha(source) or payload.get('parent_source')!=source
        or payload.get('output_protocol')!=MODE or q!=advisor.request_data(payload)
        or attempt.get('request_sha256')!=receipt['request_sha256'] or attempt.get('response_sha256')!=receipt['response_sha256']):
     raise ValueError('fragment request differs from model parent')
    bundle,_=advisor.parse_response((folder/'response.json').read_bytes(),(folder/'request.json').stat().st_size)
    if read(folder/'fragment-assembly.json')!=advisor.patch_receipt:raise ValueError('fragment composition differs')
    verify(folder,state,candidate)
   elif attempt.get('kind')=='point_patch':
    parent_id=candidate.manifest.get('parent_id')
    if not parent_id:raise ValueError('point edit missing source parent')
    from agent.generation_contract import LocalEditAdvisor
    parent=CandidateStore().load(parent_id)
    advisor=LocalEditAdvisor(config,parent.files[parent.manifest['entry']].decode())
    if config.get("generation_repair")=="projection_adaptive_edits_v1" and q!=advisor.request_data(payload):
     raise ValueError("structured source edit request does not match its parent")
    bundle,_=advisor.parse_response((folder/'response.json').read_bytes(),(folder/'request.json').stat().st_size)
    if read(folder/'point-patch-receipt.json')!=advisor.patch_receipt:raise ValueError('point edit application receipt mismatch')
   else:
    if config.get("generation_channel_control") in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
     from agent.generation_source_channel import specification,validate
     if config.get("api", "chat_completions") == "chat_completions":
      if q.get("structured_outputs")!={"regex":specification(config)["regex"]}:raise ValueError("bounded source request format changed")
     channel_receipt = receipt.get("usage", {}).get("source_channel")
     if channel_receipt is not None and channel_receipt != validate(content,config):raise ValueError("bounded source channel receipt changed")
    body,transport_receipt=source_text(choice['message']['content'],config.get('generation_transport'))
    if config.get('generation_transport') and receipt.get('usage',{}).get('source_transport')!=transport_receipt:raise ValueError('source transport normalization receipt mismatch')
    # A corrected child can descend from a model source rejected by ABI preflight.
    # Reconstruct the parent's exact bytes while checking the current delivery in full.
    bundle=source_bundle(body, archived_parent=current!=state["candidate"])
   files={x['path']:x['content'].encode() for x in bundle['files']}
   if files!=candidate.files or files!={x['path']:x['content'].encode() for x in normalized['files']}:continue
   proof={'candidate':current,'parent':candidate.manifest.get('parent_id'),'kind':attempt.get('kind','source'),'request':ref(folder/'request.json'),'response':ref(folder/'response.json'),'receipt':ref(folder/'request-state.json'),'response_id':raw['id'],'source_hashes':candidate.manifest['files'],'no_complete_kernel_example':True};break
  if proof is None:raise ValueError('delivered bytes differ from model response/rebuilt local edit')
  chain.append(proof);current=candidate.manifest.get('parent_id')
 result={'origin':'physical_model_receipts','policy':'contract_source_v6','chain':chain,'shared_first':state.get('shared_first'),'source_bytes_match':True,'manual_target_source':False}
 if any(p["kind"]=="projection_fragment" for p in chain):
  result["engineering_composition"]="specialization assignment, protocol depth, branch and indentation; model supplies selection and complete grouped reduction"
 if state.get('shared_checkpoint'):
  result['shared_checkpoint']=state['shared_checkpoint']
 return result

def qualify(state,folder):
 """Correctness delivery is independent of timing. Replay cannot gain model credit."""
 data=require_delivery(state,independent=False)
 independent=state.get('origin')=='model'
 lineage=model_lineage(state) if independent else None
 result={'producer':PRODUCER,'task':state['task'],'candidate':state['candidate'],'manifest_sha256':state['manifest_sha256'],'independent_validation':state['independent_validation'],'correctness_deliverable':True,'independent_generated_deliverable':independent,'model_lineage':lineage,'timing_required_for_correctness':False}
 profile=validation_profile(state)
 path=Path(folder)/('delivery.json' if profile=='uniform_v1' else 'delivery-'+profile+'.json')
 if state.get('requires_direct_source'):
  result['direct_source'] = data['references']['direct_source']
  path = checked(state['independent_validation']).parent / 'delivery.json'
 if path.exists() and read(path)!=result:raise ValueError('existing delivery binding changed')
 if not path.exists():save(path,result)
 state.update(correctness_deliverable=True,independent_generated_deliverable=independent,deliverable=independent,delivery_receipt=ref(path))
 return result
