"""P6 evaluation side: immutable predictions, all-pool checks, full-call measurements."""
import argparse,json,sys,os,time,subprocess,traceback,math
from pathlib import Path
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest

def load(p):return json.loads(Path(p).read_bytes())

def verify(root):
 spec=load(root/'protocol.json')
 for n,sha in spec['source_hashes'].items():assert digest(ROOT/n)==sha,n
 for n,sha in spec['input_hashes'].items():assert digest(root/n)==sha,n
 for n,sha in load(root/'implementation-freeze.json')['files'].items():assert digest(ROOT/n)==sha,n
 assert load(root/'predictions.json')['protocol_sha256']==digest(root/'protocol.json')
 return spec

def failure_witness(work,shape,seed,args):
 import torch
 from optimization.projection_precision_study import post,compare,bits_value
 from analysis.projection_precision import exact_dot
 a,b,bias=args;p=torch.mm(a.float(),b.float());ref={'P':p,**post(p,bias)};c=torch.mm(a,b);obs=post(c,bias)
 summary,mask=compare(obs['Y'],ref['Y']);coords=[tuple(v) for v in mask.nonzero()[:3].tolist()]
 points=[];vectors={}
 for i,(r,j) in enumerate(coords):
  ar=a[r].cpu();bc=b[:,j].cpu().contiguous()
  oracle=exact_dot((ar.view(torch.int16).int()&65535).tolist(),(bc.view(torch.int16).int()&65535).tolist())
  points.append({'coordinate':[r,j],'reference':{s:bits_value(v[r,j]) for s,v in ref.items()},'observed':{s:bits_value(v[r,j]) for s,v in obs.items()},'oracle':oracle,'dot_FP64':float(torch.dot(ar.double(),bc.double()))})
  vectors[str(i)]={'A_row':ar,'B_col':bc,'bias':bias[j].cpu()}
 repeated=post(torch.mm(a,b),bias)['Y']
 torch.save({'Y':obs['Y'].cpu(),'reference_Y':ref['Y'].cpu(),'coordinate_vectors':vectors},work/'first-failure.pt')
 result={'scope':'post-label diagnostic, never fed to frozen selectors','shape':shape,'seed':seed,'path':'half_output','P':'library pre-C product unobservable','summary':summary,'points':points,'repeat_exact':torch.equal(obs['Y'],repeated),'C_injection_exact':torch.equal(obs['Y'],post(c,bias)['Y']),'tensor_file':str(work/'first-failure.pt'),'tensor_sha256':digest(work/'first-failure.pt')}
 save(work/'first-failure.json',result);return result

def worker(root,phase):
 import torch
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle,tensor_hash,current_toolchain
 from runner.workload_measure import build_trusted,normal_pair,allocation,gemm_witness
 from runner.workload_protocol import resource_preflight,noise_gate
 from runner.device import verify_assigned_device
 from runner.environment import pci_load_window
 from kernels.hcu.projection_dispatch_fp16 import half_output
 from optimization.unseen_dispatch import FrozenDispatch,choose
 spec=verify(root);device=verify_assigned_device();assert device['pci_bus_id']==spec['pci']
 torch.set_num_threads(1);os.sched_setaffinity(0,[16]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 task=get_task_adapter('matmul_bias_silu_v1').task;table=load(root/'development-table.json');pred=load(root/'predictions.json');work=root/phase
 result={'id':spec['id']+'/'+phase,'pid':os.getpid(),'device':device,'toolchain':current_toolchain(),'protocol_sha256':digest(root/'protocol.json'),'predictions_sha256':digest(root/'predictions.json'),'status':'running','shapes':[],'started_unix':time.time(),'load_before':pci_load_window(spec['pci'],samples=3)}
 save(work/'report.json',result)
 try:
  with torch.no_grad():
   for index,item in enumerate(spec['workloads']):
    shape=item['shape_M_N_K'];key='x'.join(map(str,shape));m,n,k=shape;folder=work/key;folder.mkdir(parents=True,exist_ok=True)
    row={'shape':shape,'model':item['model'],'candidate_checks':[],'policy_checks':[],'inputs':[],'timings':{},'candidate_timings':{},'cold_dispatch':{},'allocations':{}}
    result['shapes'].append(row);row['resource_preflight']=resource_preflight(task.key,shape,free_bytes=torch.cuda.mem_get_info()[0]);assert row['resource_preflight']['admitted']
    started=time.perf_counter();late,records=build_trusted(ROOT/'kernels/hcu/matmul_lifecycle_fp16.py',shape,{'block':256,'threads':256},folder/'compiled-late256')
    row['cold_build_seconds']=time.perf_counter()-started;row['compiled']=records
    functions={'late256':late.return_tensor,'fp32_eager':task.reference.reference,'half_output':half_output}
    runtimes={p:FrozenDispatch(table,p,functions,shape) for p in spec['policies']}
    row['prediction']=pred['rows'][index];assert row['prediction']['shape_M_N_K']==shape
    for p in spec['policies']:assert choose(table,shape,p)==row['prediction']['choices'][p]
    timing_values=None
    for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
     cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed});args=tuple(x.to('cuda') for x in cpu)
     row['inputs'].append({'pattern':pattern,'seed':seed,'tensor_hash':tensor_hash(*cpu)})
     for name,fn in functions.items():
      c=check_call(task,fn,args,atol=task.atol,rtol=task.rtol);row['candidate_checks'].append({'candidate':name,'pattern':pattern,'seed':seed,**c})
      if phase=='evaluation' and name=='half_output' and c['status']!='provisional_pass' and not (work/'first-failure.json').exists():
       result['postlabel_first_failure']=failure_witness(work,shape,seed,args)
      if seed==2026:row['candidate_checks'].append({'candidate':name,'lifecycle':True,**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
     for name,fn in runtimes.items():
      c=check_call(task,fn,args,atol=task.atol,rtol=task.rtol);row['policy_checks'].append({'policy':name,'pattern':pattern,'seed':seed,**c})
      if seed==2026:row['policy_checks'].append({'policy':name,'lifecycle':True,**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
     if seed==2026:
      timing_values=args
      if phase=='evaluation':torch.save({'args':cpu,'shape':shape,'seed':seed,'hash':tensor_hash(*cpu)},folder/'timing-input.pt')
     save(work/'report.json',result)
    combined={**{'candidate:'+k:v for k,v in functions.items()},**{'policy:'+k:v for k,v in runtimes.items()}}
    row['rounding']=gemm_witness(shape,combined,task.reference.reference)
    row['candidate_valid']={name:all(c['status']=='provisional_pass' for c in row['candidate_checks'] if c['candidate']==name) and all(v['implementations']['candidate:'+name]['exact_pass'] for v in row['rounding'].values()) for name in functions}
    row['policy_valid']={name:all(c['status']=='provisional_pass' for c in row['policy_checks'] if c['policy']==name) and all(v['implementations']['policy:'+name]['exact_pass'] for v in row['rounding'].values()) for name in runtimes}
    # Additional dynamic-weight swap/ABA checks; never use test labels to alter a dispatcher.
    a,b,bias=timing_values;backup=b.clone();row['weight_checks']={}
    for name,fn in combined.items():
     b.copy_(backup);old=fn(a,b,bias);snapshot=old.clone();b.mul_(.5);new=fn(a,b,bias)
     from optimization.projection_precision_study import compare
     mutated=compare(new,task.reference.reference(a,b,bias))[0]['passed'];swapped=backup*.25
     swap=compare(fn(a,swapped,bias),task.reference.reference(a,swapped,bias))[0]['passed'];b.copy_(backup)
     restored=compare(fn(a,b,bias),task.reference.reference(a,b,bias))[0]['passed']
     ok=mutated and swap and restored and torch.equal(old,snapshot)
     row['weight_checks'][name]={'mutated':mutated,'swapped':swap,'ABA':restored,'old_output':torch.equal(old,snapshot),'passed':ok}
     typ,label=name.split(':');row[typ+'_valid'][label]=row[typ+'_valid'][label] and ok
    b.copy_(backup);del backup
    reference_id='late256' if phase=='evaluation' else load(root/'confirmation-spec.json')['oracle_by_shape'][key]
    assert row['candidate_valid'][reference_id]
    base=lambda:functions[reference_id](*timing_values);windows=[]
    for attempt in range(2):
     controls=[normal_pair(base,base) for _ in range(2)];windows.append({'controls':controls,'gate':noise_gate(controls)})
     if windows[-1]['gate']['passed']:break
    row['windows']=windows;row['qualified']=windows[-1]['gate']['passed']
    for name,fn in functions.items():
     if not row['candidate_valid'][name]:continue
     call=lambda fn=fn:fn(*timing_values);row['candidate_timings'][name]=normal_pair(base,call);row['allocations']['candidate:'+name]=allocation(call)
    row['evaluation_pool_oracle']=min(row['candidate_timings'],key=lambda name:row['candidate_timings'][name]['candidate']['median_us'])
    oracle_id=row['evaluation_pool_oracle'] if phase=='evaluation' else reference_id;row['timing_oracle']=oracle_id
    oracle=lambda:functions[oracle_id](*timing_values)
    for name,fn in runtimes.items():
     assert fn.cache[tuple(shape)]==row['prediction']['choices'][name]
     if not row['policy_valid'][name]:continue
     fn.cache.clear();torch.cuda.synchronize();start=time.perf_counter_ns();fn(*timing_values);torch.cuda.synchronize()
     row['cold_dispatch'][name]={'first_uncached_dispatch_fullcall_us_in_warm_process':(time.perf_counter_ns()-start)/1000,'scope':'libraries already warmed by correctness; cold compilation recorded separately; not processcoldstart'}
     call=lambda fn=fn:fn(*timing_values);row['timings'][name]=normal_pair(oracle,call);row['allocations']['policy:'+name]=allocation(call)
    row['runtime_fallbacks']={name:fn.fallbacks for name,fn in runtimes.items()}
    row['qualified']=row['qualified'] and all(t['stable'] for t in list(row['candidate_timings'].values())+list(row['timings'].values()))
    save(work/'report.json',result)
    if phase=='evaluation' and index==0:
     save(root/'first-pair.json',{'run_id':result['id'],'shape':shape,'prediction':row['prediction'],'candidate_valid':row['candidate_valid'],'policy_valid':row['policy_valid'],'pool_oracle':row['evaluation_pool_oracle'],'raw_report':str(work/'report.json'),'visibility':'postprediction evaluation side only'})
    print('P6',phase,key,row['candidate_valid'],'oracle',row['evaluation_pool_oracle'],{p:round(t['candidate']['median_us'],3) for p,t in row['timings'].items()},flush=True)
   result['status']='completed';result['qualified']=all(r['qualified'] for r in result['shapes'])
 except Exception:result.update(status='failed',error=traceback.format_exc());raise
 finally:
  result['finished_unix']=time.time();result['load_after']=pci_load_window(spec['pci'],samples=3);save(work/'report.json',result)

def dispatch(root,phase):
 from optimization.jobs import device_slot
 from runner.device_pool import binding_environment,MASKS,scan,choose
 verify(root);selected=load(root/'device-selection.json')['selected'];work=root/phase;work.mkdir(parents=True,exist_ok=True)
 if (work/'intent.json').exists():raise ValueError('existing identity intent: inspect receipt, no blind retry')
 save(work/'intent.json',{'phase':phase,'unix':time.time(),'protocol_sha256':digest(root/'protocol.json'),'predictions_sha256':digest(root/'predictions.json')})
 env=binding_environment(selected);env.update(PYTHONPATH=str(ROOT),TILELANG_DISABLE_CACHE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with device_slot(ROOT/'results/source_optimization'/('.card-'+selected['pci_bus_id'].replace(':','_')+'.lock'),wait_seconds=600):
  devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env={k:v for k,v in env.items() if k not in MASKS},text=True))
  rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
  save(work/'device-admission.json',{'observations':rows,'required_pci':selected['pci_bus_id']})
  cmd=[sys.executable,'-m','optimization.unseen_dispatch_study',str(root),phase,'--worker']
  record=run_command(cmd,work/'process.log',timeout_seconds=900,output_limit_bytes=8*2**20,env=env);save(work/'process.json',{**record,'command':cmd})
 print(phase,record['status'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['evaluation','confirm1','confirm2']);p.add_argument('--worker',action='store_true');a=p.parse_args()
 if a.worker:worker(a.root,a.phase)
 else:dispatch(a.root,a.phase)
