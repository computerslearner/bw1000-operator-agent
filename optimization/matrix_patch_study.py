"""Open dynamic-ABI patches informed by separately measured matrix capabilities."""
import argparse,ast,copy,json,shutil,subprocess,time
from pathlib import Path
from runner.contract import ROOT
from runner.process import save
from runner.observation import digest
from optimization.open_projection import load,verify,dispatch,profile,baseline,validate_patch,PATCH_SYSTEM
from optimization.candidates import CandidateStore


def validate_model_patch(parent,child):
 text=child.get('implementation.py',b'').decode()
 allowed='from runner.matrix_library import fp16_fp32\n'
 for node in ast.walk(ast.parse(text)):
  if isinstance(node,ast.ImportFrom) and node.module=='runner.matrix_library':
   if node.level or len(node.names)!=1 or node.names[0].name!='fp16_fp32' or node.names[0].asname:raise ValueError('only exact trusted mixed GEMM API import permitted')
 normalized={**child,'implementation.py':text.replace(allowed,'import torch\n').encode()}
 # Preserve unchanged-source detection before normalizing an import for the existing policy.
 if parent==child:raise ValueError('unchanged source')
 validate_patch({**parent,'implementation.py':parent['implementation.py'].replace(allowed.encode(),b'import torch\n')+b'\n'},normalized)


def register(root):
 if (root/'protocol.json').exists():return verify(root)
 previous=ROOT/'results/engineering/bw1000_workloads/open_patch03';spec=copy.deepcopy(load(previous/'protocol.json'))
 files=list(spec['source_hashes'])+['optimization/matrix_patch_study.py','optimization/matrix_capability.py','runner/matrix_library.py','scripts/probe_matrix_path.cpp','kernels/hcu/matrix_probe_fp16.py','runtime/matrix04/mixed_gemm.so']
 spec.update(id='bw1000-matrix-path04',git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),pci=load(root/'device-selection.json')['selected']['pci_bus_id'],source_hashes={p:digest(ROOT/p) for p in files},conditions=['dynamic'],frozen_unix=time.time())
 spec['model_budget']={'max_calls':3,'evaluated_patch_limit':2,'stop':'advise; 2 evaluated source patches; or 3 charged real requests; last slot for repair, no same identity retry','motivation':'previous model could not compile native MMAC; now supply measured name mapping/native+library scope with counterexamples','information_causality':'no information-withheld matched control; feasibility only'}
 spec['capabilities']={'summary_sha256':digest(root/'capability-summary.json'),'raw_results_sha256':digest(root/'capability/capability-results.json'),'tilelang_alias_sha256':digest(root/'capability/tilelang-alias/results.json'),'native_ISA_sha256':digest(root/'capability/mode1/isa-equivalence.json'),'allowed_trusted_API':'from runner.matrix_library import fp16_fp32','scoped_alias_allowed':True,'formal_T128_native_and_library':'numeric failures retained; no performance timing of unqualified shape','developer_not_model':True}
 spec['contract']={'dynamic':'FP16 B may change everycall; no preprocessing or cached weights; all allocation/conversion/dispatch/launch costs included','rounding':'C->FP16, C+bias->FP16, FP32 SiLU, FP16 output','branching':'shape-based dispatch allowed inside implementation.py; unverified shape uses same parent, no timing/test inspection','reuse_R':[]}
 for p in files:
  dest=root/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/p,dest)
 parent=CandidateStore().load(spec['parent']['candidate_id']);parent.materialize(root/'parent-bundle')
 save(root/'protocol.json',spec);return spec


SYSTEM=PATCH_SYSTEM+'''\n本轮提供经过开发者实机验证的能力信息，不是你新发现的贡献。允许精确导入from runner.matrix_library import fp16_fp32，返回新FP32Product，动态FP16 A/B，没有权重缓存，内部库ISA未知。只在实测通过的形状使用；T128原生MMAC及mixed库虽FP32累加见证通过，正式随机契约失败，禁止直接宣称全域正确。允许根据M选择可靠路径并为其它形状保留已确认父实现。也允许在单kernel内用T.import_source加入已验证名称映射宏，禁止修改第三方文件。只报告可检验假设，不把能力探针当模型成功。'''


def agents(root):
 from agent.advisor import Advisor
 from agent.source_workflow import proposal_patch
 from optimization.study_runtime import model_slot
 spec=verify(root);store=CandidateStore();parent=store.load(spec['parent']['candidate_id']);current=parent;work=root/'agents';work.mkdir(exist_ok=True)
 if (root/'agent-results.json').exists():return
 base=load(root/'baseline/dynamic/report.json');capture=load(root/'profiles/dynamic/parent/analysis.json');capability=load(root/'capability-summary.json');history=[];evaluated=0
 for turn in range(1,4):
  if evaluated>=2:break
  directory=work/str(turn);directory.mkdir(exist_ok=True)
  if (directory/'request.json').exists():raise ValueError('unresolved model turn; inspect saved receipt before continuation')
  evidence=['parent:source','parent:normal','parent:profile','contract:rounding','contract:dynamic','capability:native','capability:library','capability:counterexamples']+['trial:'+str(i+1) for i in range(len(history))]
  payload={'task':'matmul_bias_silu_v1','condition':'dynamic','shape_axes':'M,N,K','shapes':spec['shapes_M_N_K'],'parent_source':{p:d.decode() for p,d in parent.files.items()},'current_source':{p:d.decode() for p,d in current.files.items()},'parent_selection':spec['parent'],'call_contract':spec['contract'],'numerical_contract':spec['inputs'],'capability_summary':capability,'measured_profile':capture,'parent_normal':base,'history':history,'evidence_ids':evidence,'remaining_calls':4-turn,'focus':'write an actual source patch on fastest confirmed late256 using measured feasible paths; shape dispatch and fallback allowed; capability bridge/macro are developer inputs, your contribution is source adaptation and measured incremental behavior'}
  save(directory/'visible-context.json',payload);entry={'turn':turn,'parent_id':current.id}
  try:
   with model_slot(root,spec,time.monotonic()+180,'matrix_patch',turn=turn):proposal,usage=Advisor(spec['model'],system=SYSTEM).propose(payload,directory,300)
   entry['usage']=usage;save(directory/'proposal.json',proposal);patch=proposal_patch(proposal,current.files,set(evidence),allow_patch=True)
   if patch is None:entry.update(status='advice',proposal=proposal);history.append(entry);break
   (directory/'proposal.diff').write_bytes(patch);candidate=store.apply('matmul_bias_silu_v1',current.id,patch);validate_model_patch(current.files,candidate.files);candidate.materialize(directory/'candidate-bundle')
   entry.update(model_source_patch=True,candidate_id=candidate.id,patch_sha256=digest(directory/'proposal.diff'),hypothesis=proposal['hypothesis']);save(directory/'review.json',{'candidate_id':candidate.id,'manifest_sha256':candidate.manifest_sha256,'patch_sha256':entry['patch_sha256'],'review':'allowed single source, exact trusted API, full isolated evaluation; user authorized source study','developer_capabilities_separate':True})
   process=dispatch(root,'dynamic',candidate,directory/'evaluation')
   if process['status']!='passed':raise RuntimeError('isolated candidate process '+process['status'])
   result=load(directory/'evaluation/report.json');entry.update(status='evaluated',report=str(directory/'evaluation/report.json'),correctness=result['correctness'],qualified=result['qualified'],geomean_us=result.get('candidate_geomean_us'),decision=result.get('decision'),diagnostics={'error':result.get('error'),'failed_shapes':[{'shape':r['shape'],'valid':r.get('valid'),'failed_checks':[c for c in r['checks'] if c['status']!='provisional_pass'],'rounding':r.get('rounding')} for r in result['shapes'] if not r.get('valid')]});evaluated+=1
   if result['correctness']:current=candidate
  except Exception as error:entry.update(status='failed',error=type(error).__name__+': '+str(error))
  history.append(entry);save(root/'agent-progress.json',{'history':history})
 valid=[h for h in history if h.get('correctness') and h.get('qualified')];best=min(valid,key=lambda h:h['geomean_us']) if valid else None
 save(root/'agent-results.json',{'history':history,'actual_requests':len(list(work.glob('*/request.json'))),'terminal':True,'best_for_confirmation':best,'protocol_sha256':digest(root/'protocol.json'),'no_causal_capability_information_claim':True});print('agent terminal',len(history),flush=True)


def confirm(root):
 spec=verify(root);state=load(root/'agent-results.json');assert state['terminal'];key=state['best_for_confirmation']['candidate_id'] if state['best_for_confirmation'] else spec['parent']['candidate_id'];p=root/'confirmation-spec.json'
 if not p.exists():save(p,{'agent_results_sha256':digest(root/'agent-results.json'),'candidate_id':key,'repeats':[1,2],'order':[1,2],'frozen_unix':time.time()})
 assert load(p)['agent_results_sha256']==digest(root/'agent-results.json');candidate=CandidateStore().load(key)
 for repeat in [1,2]:
  result=dispatch(root,'dynamic',candidate,root/'confirmation'/str(repeat))
  if result['status']!='passed':raise RuntimeError('confirmation process failed')
  print('confirmed',repeat,flush=True)
 profile(root,'dynamic',candidate,root/'profiles/dynamic/selected')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('operation',choices=['register','baseline','agents','confirm']);a=p.parse_args();root=a.root.resolve()
 if a.operation=='register':print(register(root)['id'])
 elif a.operation=='baseline':baseline(root)
 elif a.operation=='agents':agents(root)
 else:confirm(root)
