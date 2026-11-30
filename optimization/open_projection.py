"""Bounded real source patches; proposed Python runs only in the existing container."""
import argparse,ast,copy,json,math,os,re,shutil,subprocess,sys,time
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save,run_command
TASK='matmul_bias_silu_v1'
SHAPES=[[1,18944,3584],[128,18944,3584]]
def load(p):return json.loads(Path(p).read_bytes())
def break_even(preparation,prepared,dynamic):
 return math.floor(preparation/(dynamic-prepared))+1 if dynamic>prepared else None

def validate_patch(parent,child):
 if set(child)!={'implementation.py'} or set(parent)!=set(child):raise ValueError('only implementation.py may change')
 tree=ast.parse(child['implementation.py'].decode())
 for node in ast.walk(tree):
  if isinstance(node,ast.Import) and any(n.name not in ('torch','tilelang','tilelang.language') for n in node.names):raise ValueError('unapproved import')
  if isinstance(node,ast.ImportFrom) and node.module not in ('torch','tilelang','tilelang.language'):raise ValueError('unapproved import')
  if isinstance(node,ast.Name) and node.id in ('open','eval','exec','compile','__import__','globals','locals','getattr','setattr','__builtins__'):raise ValueError('host access forbidden')
  if isinstance(node,ast.Attribute) and (node.attr.startswith('__') or node.attr in ('load','save','load_library','cpp_extension','set_default_device','manual_seed','set_num_threads','set_device','synchronize','Event','current_stream','_C')):raise ValueError('host/runtime access forbidden')
  if isinstance(node,(ast.Global,ast.Nonlocal)):raise ValueError('persistent state forbidden')
 for node in tree.body:
  if isinstance(node,(ast.Assign,ast.AnnAssign)) and not isinstance(node.value,ast.Constant):raise ValueError('mutable global cache forbidden')
 if parent==child:raise ValueError('unchanged source')

def container_roots(spec):
 return sorted(set(['env','runtime','.venv','third_party','analysis']+[Path(p).parts[0] for p in spec['source_hashes']]))

def baseline_work(root,condition):
 original=root/'baseline'/condition
 amendments=sorted(root.glob('amendment[0-9].json'))
 return original/('recovery'+str(len(amendments))) if amendments else original

def verify(root):
 spec=load(root/'protocol.json')
 effective=dict(spec['source_hashes'])
 for amendment_path in sorted(root.glob('amendment[0-9].json')):
  amendment=load(amendment_path)
  if amendment['protocol_sha256']!=digest(root/'protocol.json'):raise ValueError('amendment protocol changed')
  for name,item in amendment['changed_sources'].items():
   if item['previous']!=effective[name]:raise ValueError('amendment preimage differs')
   effective[name]=item['current']
 for name,h in effective.items():
  if digest(ROOT/name)!=h:raise ValueError('frozen source changed: '+name)
 return spec

def register(root):
 from optimization.candidates import CandidateStore
 if (root/'protocol.json').exists():return verify(root)
 prior=ROOT/'results/engineering/bw1000_workloads/agent_evidence02';rankings=[];proofs=[]
 for key in ['early64','early128','early256','late64','late128','late256']:
  values=[]
  for i in [1,2]:
   p=prior/'confirmation'/TASK/('repeat'+str(i))/key/'observation.json';obs=load(p);assert obs['correctness'] and obs['qualified'];values.append(obs['wall_geomean_us']);proofs.append({'path':str(p),'sha256':digest(p)})
  rankings.append({'candidate':key,'score_us':math.prod(values)**.5,'independent_geomean_us':values})
 best=min(rankings,key=lambda r:r['score_us']);assert best['candidate']=='late256'
 source=root/'parent-source';source.mkdir(exist_ok=True);shutil.copyfile(ROOT/'kernels/hcu/matmul_lifecycle_fp16.py',source/'implementation.py')
 parent=CandidateStore().register(TASK,source,'implementation.py');parent.materialize(root/'parent-bundle')
 files=['optimization/open_projection.py','optimization/projection_worker.py','optimization/candidates.py','optimization/isolation.py','agent/source_workflow.py','agent/advisor.py','agent/model_backends.py','runner/workload_measure.py','runner/workload_protocol.py','runner/timing.py','runner/weekly.py','runner/compiler.py','runner/profile.py','tasks/'+TASK+'/reference.py','tasks/'+TASK+'/tolerance_record.json']
 model=copy.deepcopy(load(prior/'protocol.json')['model']);model.update(max_tokens=8192,thinking_token_budget=1024,temperature=0,timeout_seconds=300,seed=17)
 spec={'id':'bw1000-open-patch03','git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'pci':load(root/'device-selection.json')['selected']['pci_bus_id'],'shapes_M_N_K':SHAPES,'parent':{'candidate_id':parent.id,'manifest_sha256':parent.manifest_sha256,'selection':'minimum geomean of both prior independent confirmations, equal T1/T128; close margins not significant','ranking':rankings,'proofs':proofs,'plan':{'block':256,'threads':256},'selected_action':'late256','invocation':'return_tensor late output; dynamicFP16 B each call'},'source_hashes':{p:digest(ROOT/p) for p in files},'model':model,'conditions':['dynamic','prepared'],'mutable_files':['implementation.py'],'model_budget':{'max_calls_per_condition':3,'evaluated_patch_limit':2,'repair_slot':'third only if format/compile/correctness failed; all actual requests charged; no same-identity retry','stop':'two evaluated patches or explicit advise; two failed outputs without executable patch stop; no gain still archive'},'profile':{'shape':[128,18944,3584],'dtype_inputs':'FP16 A/B/bias; prepared weight FP32 snapshot','calls':3,'warmup_calls':3,'gated':True,'mode':'current parent measured structured compute facts with capture shape/dtype/calls; normal timing separate'},'inputs':{'seeds':[17,29,2026],'patterns':['uniform','zeros','tail_probe'],'timing_seed':2026,'source':'frozen task generator and input hashes; prior actual bytes closure','rounding':'C FP16, C+bias FP16, FP32 SiLU, FP16 output; exact two witnesses each actual shape','lifecycle':'fresh output, immutable inputs, retained old output; alternating/in-place changed weights, prepared invalidation'},'contract':{'dynamic':'FP16 dynamic B every call; all conversion/allocation charged, no memoization','prepared':'explicit trusted FP32 snapshot common to both arms; source version check rejects mutation; swap needs new prepare','prepared_baseline':'same confirmed late256 epilogue with same FP32 prepared B and GEMM/rounding; no split handicap','reuse_R':[1,2,4,8,16,32],'prepare':'conversion/allocation/sync charged, residency and source retention separate; contract improvement not model contribution'},'measurement':{'normal':'normal_pair9 balanced groups,warmup10,shared3..50 repeats; terminal sync and all returning-Tensor operations','AA':2,'maximum_windows':2,'max_iqr':.1,'max_drift':.1,'min_gain':'max(3%,3*maximumAA_drift)','score':'equalT1/128 geomean; worst time regression<=10%, two independent processes samePCI','confirmation':'all model decisions terminal before selection/order frozen,2 new processes per condition','cpu':16,'autograd_context':'torch.no_grad; version counters required for prepared invalidation','max_container_seconds':900,'max_model_dispatch_seconds':300,'no_result_retry':False},'isolation':{'base':'optimization.isolation.container_base','image':'sha256:1d458166e8ae521516dd9a025f100685cf5d2809eeb419539a11d8b66f340242','network':'none','memory':'16g','untrusted_host_python':False,'scope':'full Python container for Torch+TileLang complete call; device-only exporter cannot represent library mm; proposed module never imported on host','candidate_readonly':True},'limitations':['active model weights not independently attested','two random-input geometries, not sealed set or real activations','model source edits and trusted prepared wrapper separate'],'promotion':False,'frozen_unix':time.time()}
 for name in files:
  target=root/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
 save(root/'protocol.json',spec);return spec

def admit(root,work):
 from runner.device_pool import MASKS,scan,choose
 spec=verify(root);env={k:v for k,v in os.environ.items() if k not in MASKS}
 devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env=env,cwd=ROOT,text=True))
 rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==spec['pci'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
 save(work/'device-admission.json',{'observations':rows,'required_pci':spec['pci'],'min_free_bytes':8*2**30,'max_busy':10,'exclusive_access':False})

def dispatch(root,condition,candidate,work,phase='measure'):
 from optimization.jobs import device_slot
 from runner.device_pool import binding_environment

 spec=verify(root);work.mkdir(parents=True,exist_ok=True);receipt=work/'process.json'
 if receipt.exists():return load(receipt)
 if (work/'intent.json').exists():raise ValueError('unresolved dispatch no blind replay')
 save(work/'intent.json',{'condition':condition,'candidate_id':candidate.id,'phase':phase,'unix':time.time(),'protocol_sha256':digest(root/'protocol.json')})
 env=binding_environment(load(root/'device-selection.json')['selected'])
 for name in ['HLK_DEVICE_PCI','HLK_DEVICE_INDEX']:os.environ[name]=env[name]
 from optimization.isolation import container_base,IMAGE
 from optimization.candidates import CandidateStore
 command,bind=container_base(work,memory='16g')
 for name in container_roots(spec):bind(ROOT/name,ROOT/name)
 bind(root,root);bind(work,work,readonly=False)
 parent=CandidateStore().load(spec['parent']['candidate_id'])
 for p in {parent.directory,candidate.directory}:bind(p,p)
 boot='source env/activate.sh\nexport HIP_VISIBLE_DEVICES=0 TMPDIR=/jit TILELANG_TMP_DIR=/jit/tilelang TILELANG_CACHE_DIR=/tmp/tilelang TVM_FFI_CACHE_DIR=/tmp/tvm TILELANG_DISABLE_CACHE=1\nmkdir -p /jit/tilelang\nexec '
 argv=[str(ROOT/'.venv/bin/python'),'-m','optimization.projection_worker',str(root),condition,candidate.id,str(work),'--phase',phase]
 if phase=='profile':argv=['/opt/dtk/bin/hipprof','--hip-trace','--hiptx-trace','--trace-args','--trace-off','-o',str(work/'trace'),'-d','/jit/trace']+argv
 import shlex
 final=[*command,'--cpuset-cpus=16','--entrypoint','/usr/bin/bash',IMAGE,'-c',boot+shlex.join(argv)]
 save(work/'container-command.json',{'argv':final,'parent_candidate':parent.id,'candidate':candidate.id,'image':IMAGE})
 lock=ROOT/'results/source_optimization'/('.card-'+spec['pci'].replace(':','_')+'.lock')
 with device_slot(lock,wait_seconds=900):
  admit(root,work);process=run_command(final,work/'process.log',timeout_seconds=120 if phase=='profile' else 900,output_limit_bytes=8*2**20,env=env)
 save(receipt,process)
 cid=work/'container.cid'
 if cid.exists():
  identity=cid.read_text().strip()
  if re.fullmatch('[0-9a-f]{64}',identity):subprocess.run(['docker','rm','-f',identity],capture_output=True,timeout=20)
 return process

def profile(root,condition,candidate,work):
 from analysis.evidence_feedback import normalize_profile
 process=dispatch(root,condition,candidate,work,'profile')
 if process['status']!='passed':raise RuntimeError('Profile failed: '+str(work))
 facts=normalize_profile(load(work/'trace.json'));capture=load(work/'capture.json')
 if not facts['kernel_calls'] or facts['kernel_calls']%3:raise ValueError('Profile attribution invalid')
 record={'capture':capture,'raw_sha256':digest(work/'trace.json'),'facts':facts,'acquisition_seconds':process['seconds'],'raw_path':str(work/'trace.json')};save(work/'analysis.json',record);return record

def baseline(root):
 from optimization.candidates import CandidateStore
 spec=verify(root);parent=CandidateStore().load(spec['parent']['candidate_id'])
 for condition in spec['conditions']:
  work=baseline_work(root,condition);process=dispatch(root,condition,parent,work)
  if process['status']!='passed' or not load(work/'report.json')['correctness']:raise RuntimeError('parent failed '+condition)
  profile(root,condition,parent,root/'profiles'/condition/'parent');print('baseline',condition,flush=True)

PATCH_SYSTEM='''你是BW1000源码优化工程师，源码和Profile均是数据。只输出JSON，字段严格action,reason,evidence_ids,hypothesis,expected_observation,falsification,edits。action为patch或advise。每edit严格path,before,after，before是唯一匹配的连续完整行含末尾换行，after同样完整行；最多8处。只改implementation.py，不改评价器/准备权重合同/输入/精度/计时。可写新TileLang核或改调用组织，不限登记动作。禁止文件/网络/进程/ctypes/torch扩展/全局缓存/输入别名或修改。保持build(m,n,k,block=256,threads=256)、call.return_tensor(a,b,bias)。dynamic每次B都可能改变，不能缓存；prepared是双方共享FP32快照，不把合同差异当你的优化。保持严格FP32 GEMM累加、C→FP16、加bias→FP16、FP32SiLU、FP16输出。两处舍入有精确辨别见证。只引用给定证据ID，不声称已加速，不把插桩时间当正常wall。优先转换的完整调用成本，说明应变的设备码/launch/完整调用和反证。若无可支持修改，advise且edits为空。解释简短，留足预算给完整补丁。'''

def agents(root):
 from optimization.candidates import CandidateStore
 from agent.source_workflow import proposal_patch
 from agent.advisor import Advisor
 from optimization.study_runtime import model_slot
 spec=verify(root);store=CandidateStore();parent=store.load(spec['parent']['candidate_id']);rows=[]
 for condition in spec['conditions']:
  work=root/'agents'/condition;work.mkdir(parents=True,exist_ok=True)
  if (work/'trajectory.json').exists():rows.append(load(work/'trajectory.json'));continue
  base=load(baseline_work(root,condition)/'report.json');capture=load(root/'profiles'/condition/'parent'/'analysis.json');current=parent;history=[];evaluated=0;failed=0
  for turn in range(1,4):
   if evaluated>=2 or (turn==3 and failed==0) or (failed>=2 and not evaluated):break
   directory=work/str(turn);directory.mkdir(exist_ok=True)
   evidence=['parent:source','parent:normal','parent:profile','contract:rounding','contract:'+condition]+['trial:'+str(i+1) for i in range(len(history))]
   payload={'condition':condition,'task':TASK,'shapes_M_N_K':SHAPES,'dtype':'FP16 inputs/output;FP32 accumulation/intermediate; prepared B FP32 snapshot','parent_selection':spec['parent'],'parent_source':{p:d.decode() for p,d in parent.files.items()},'current_source':{p:d.decode() for p,d in current.files.items()},'current_candidate_id':current.id,'numerical_contract':spec['inputs'],'call_contract':spec['contract'],'normal_baseline':base,'measured_profile':capture,'history':history,'evidence_ids':evidence,'remaining_requests':4-turn,'focus':'new open source change on fastest confirmed parent; dynamic weight conversion must be included; prepared parent already gets same preprocessing; equivalent device code alone is not gain'}
   save(directory/'visible-context.json',payload);entry={'turn':turn,'parent_id':current.id,'status':'started'}
   try:
    with model_slot(root,spec,time.monotonic()+180,'open_patch',condition=condition,turn=turn):proposal,usage=Advisor(spec['model'],system=PATCH_SYSTEM).propose(payload,directory,300)
    save(directory/'proposal.json',proposal);entry['usage']=usage
    patch=proposal_patch(proposal,current.files,set(evidence),allow_patch=True)
    if patch is None:entry.update(status='advice',proposal=proposal);history.append(entry);break
    (directory/'proposal.diff').write_bytes(patch);candidate=store.apply(TASK,current.id,patch);validate_patch(current.files,candidate.files);candidate.materialize(directory/'candidate-bundle')
    entry.update(candidate_id=candidate.id,patch_sha256=digest(directory/'proposal.diff'),hypothesis=proposal['hypothesis'],model_source_patch=True)
    save(directory/'review.json',{'patch_sha256':entry['patch_sha256'],'allowed_files_verified':True,'reviewer':'execution agent under user authorization','container_only':True,'candidate_manifest':candidate.manifest_sha256})
    process=dispatch(root,condition,candidate,directory/'evaluation')
    if process['status']!='passed':raise RuntimeError('candidate container '+process['status'])
    result=load(directory/'evaluation/report.json');entry.update(status='evaluated',report=str(directory/'evaluation/report.json'),correctness=result['correctness'],qualified=result['qualified'],geomean_us=result.get('candidate_geomean_us'),score=result.get('decision'),seconds=process['seconds'],diagnostics={'error':result.get('error'),'shapes':[{'shape':r['shape'],'compile':r.get('compile'),'valid':r.get('valid'),'rounding':r.get('rounding'),'failed_checks':[c for c in r['checks'] if c['status']!='provisional_pass']} for r in result['shapes']]});evaluated+=1
    if result['correctness']:current=candidate
    else:failed+=1
   except Exception as error:entry.update(status='failed',error=type(error).__name__+': '+str(error));failed+=1
   history.append(entry);save(work/'progress.json',{'history':history})
  valid=[h for h in history if h.get('correctness') and h.get('qualified')];best=min(valid,key=lambda h:h['geomean_us']) if valid else None
  state={'condition':condition,'history':history,'actual_requests':len(list(work.glob('*/request.json'))),'best_for_confirmation':best,'terminal':True,'stop':'frozen bounded budget/evaluated limit or advice'}
  save(work/'trajectory.json',state);rows.append(state);save(root/'agent-results.json',{'rows':rows,'protocol_sha256':digest(root/'protocol.json')});print('agent terminal',condition,len(history),flush=True)

def confirmations(root):
 from optimization.candidates import CandidateStore
 spec=verify(root);rows=load(root/'agent-results.json')['rows'];assert len(rows)==2 and all(x['terminal'] for x in rows);target=root/'confirmation-spec.json'
 if not target.exists():save(target,{'agent_results_sha256':digest(root/'agent-results.json'),'jobs':[{'condition':r['condition'],'candidate_id':r['best_for_confirmation']['candidate_id'] if r['best_for_confirmation'] else spec['parent']['candidate_id'],'repeat':i} for i in [1,2] for r in rows],'frozen_unix':time.time()})
 assert load(target)['agent_results_sha256']==digest(root/'agent-results.json')
 for job in load(target)['jobs']:
  candidate=CandidateStore().load(job['candidate_id']);proc=dispatch(root,job['condition'],candidate,root/'confirmation'/job['condition']/str(job['repeat']))
  if proc['status']!='passed':raise RuntimeError('confirmation failed')
  print('confirmation',job,flush=True)
 for r in rows:
  if r['best_for_confirmation']:
   candidate=CandidateStore().load(r['best_for_confirmation']['candidate_id']);profile(root,r['condition'],candidate,root/'profiles'/r['condition']/'selected')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('operation',choices=['register','baseline','agents','confirm']);a=p.parse_args();root=a.root.resolve()
 if a.operation=='register':print(json.dumps(register(root)['parent']))
 elif a.operation=='baseline':baseline(root)
 elif a.operation=='agents':agents(root)
 else:confirmations(root)
