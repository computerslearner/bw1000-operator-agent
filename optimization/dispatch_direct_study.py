"""Direct P6 deployment decisions, with separate three-shape family scopes."""
import argparse,json,math,os,sys,time,subprocess,traceback
from pathlib import Path
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest

def load(p):return json.loads(Path(p).read_bytes())

def balanced_result(forward,reverse):
 original=math.sqrt(forward['reference']['median_us']*reverse['candidate']['median_us'])
 selected=math.sqrt(forward['candidate']['median_us']*reverse['reference']['median_us'])
 return {'original_us':original,'nearest_domain_us':selected,'speedup':original/selected,
         'stable':forward['stable'] and reverse['stable'],
         'meaning':'geometric mean across two opposed complete-call pair directions'}

def decide_scope(rows):
 if len(rows)!=3:raise ValueError('deployment decisions require one three-shape model family')
 covered=sum(bool(r['correct']) for r in rows);complete=covered==3 and all(r.get('direct') and r.get('oracle') for r in rows)
 threshold=max([.03]+[r['minimum_gain'] for r in rows]);eligible=complete and all(r['qualified'] and r['direct']['stable'] and r['oracle']['stable'] for r in rows)
 geo=math.prod(r['direct']['speedup'] for r in rows)**(1/3) if complete else None
 worst=max(1/r['direct']['speedup']-1 for r in rows) if complete else None
 slowdown=math.prod(1/r['oracle']['speedup'] for r in rows)**(1/3) if complete else None
 oracle_worst=max(1/r['oracle']['speedup']-1 for r in rows) if complete else None
 gain=bool(eligible and geo>=1+threshold and worst<=.1)
 adequate=bool(eligible and slowdown<=1.1 and oracle_worst<=.1)
 return {'coverage':covered/3,'correct_shapes':covered,'total_shapes':3,'performance_eligible':bool(eligible),
  'geomean_speedup':geo,'worst_regression':worst,'minimum_gain':threshold,
  'geomean_slowdown_vs_pool_oracle':slowdown,'worst_regression_vs_pool_oracle':oracle_worst,
  'direct_gain_pass':gain,'oracle_adequacy_pass':adequate,'supported':gain and adequate}

def verify(root):
 spec=load(root/'protocol.json')
 for n,sha in spec['source_hashes'].items():assert digest(ROOT/n)==sha,n
 for n,sha in spec['input_hashes'].items():assert digest(root/n)==sha,n
 for n,sha in spec['prior_bindings'].items():assert digest(Path(n))==sha,n
 frozen=load(root/'implementation-freeze.json')
 for n,sha in frozen['files'].items():assert digest(ROOT/n)==sha,n
 assert digest(root/'predictions.json')==frozen['predictions_sha256']
 assert digest(root/'input-closure.json')==frozen['input_closure_sha256']
 for row in load(root/'input-closure.json')['seen_inputs']:
  assert digest(Path(row['file']))==row['sha256']
 return spec

def worker(root,phase):
 import torch
 from runner.device import verify_assigned_device
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle,tensor_hash,current_toolchain
 from runner.workload_measure import build_trusted,normal_pair,allocation,gemm_witness
 from runner.workload_protocol import resource_preflight,noise_gate
 from runner.environment import pci_load_window
 from optimization.unseen_dispatch import FrozenDispatch,choose
 from optimization.projection_precision_study import compare
 from kernels.hcu.projection_dispatch_fp16 import half_output
 spec=verify(root);work=root/phase;device=verify_assigned_device();assert device['pci_bus_id']==spec['pci']
 torch.set_num_threads(1);os.sched_setaffinity(0,[16]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 task=get_task_adapter('matmul_bias_silu_v1').task;table=load(root/'development-table.json');predictions=load(root/'predictions.json')['rows']
 result={'id':spec['id']+'/'+phase,'pid':os.getpid(),'device':device,'toolchain':current_toolchain(),'status':'running','shapes':[],'started_unix':time.time(),'predictions_sha256':digest(root/'predictions.json'),'load_before':pci_load_window(spec['pci'],samples=3)}
 save(work/'report.json',result)
 try:
  with torch.no_grad():
   for index in spec['measurement']['shape_order'][phase]:
    item=spec['workloads'][index];shape=item['shape_M_N_K'];m,n,k=shape;key='x'.join(map(str,shape));folder=work/key;folder.mkdir(parents=True,exist_ok=True)
    row={'index':index,'shape':shape,'family':item['family'],'cohort':item['cohort'],'checks':[],'inputs':[],'candidate_timings':{},'cold_dispatch':{},'allocations':{},'failure_scenarios':[]}
    result['shapes'].append(row);row['preflight']=resource_preflight(task.key,shape,free_bytes=torch.cuda.mem_get_info()[0]);assert row['preflight']['admitted']
    started=time.perf_counter();late,records=build_trusted(ROOT/'kernels/hcu/matmul_lifecycle_fp16.py',shape,{'block':256,'threads':256},folder/'compiled-late256');row['cold_build_seconds']=time.perf_counter()-started;row['compiled']=records
    functions={'late256':late.return_tensor,'fp32_eager':task.reference.reference,'half_output':half_output}
    arms={p:FrozenDispatch(table,p,functions,shape) for p in spec['arms']}
    row['prediction']=predictions[index];assert row['prediction']['shape_M_N_K']==shape
    for p in spec['arms']:assert choose(table,shape,p)==row['prediction']['choices'][p]
    combined={**{'pool:'+n:fn for n,fn in functions.items()},**{'arm:'+n:fn for n,fn in arms.items()}}
    timing_values=None
    for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
     cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed});args=tuple(x.to('cuda') for x in cpu);checksum=tensor_hash(*cpu)
     row['inputs'].append({'pattern':pattern,'seed':seed,'hash':checksum})
     if seed==2026 and index<6:
      known=next(r for r in load(root/'input-closure.json')['seen_inputs'] if r['shape']==shape);assert checksum==known['tensor_hash']
     for name,fn in combined.items():
      c=check_call(task,fn,args,atol=task.atol,rtol=task.rtol);row['checks'].append({'name':name,'pattern':pattern,'seed':seed,**c})
      if name=='arm:nearest_domain' and c['status']!='provisional_pass':row['failure_scenarios'].append({'pattern':pattern,'seed':seed,'weight':'original','check':c})
      if seed==2026:row['checks'].append({'name':name,'lifecycle':True,**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
     if seed==2026:
      timing_values=args
      if phase=='confirm1' and index>=6:torch.save({'args':cpu,'shape':shape,'seed':seed,'hash':checksum},folder/'timing-input.pt')
     save(work/'report.json',result)
    row['rounding']=gemm_witness(shape,combined,task.reference.reference)
    valid={name:all(c['status']=='provisional_pass' for c in row['checks'] if c['name']==name) and all(w['implementations'][name]['exact_pass'] for w in row['rounding'].values()) for name in combined}
    a,b,bias=timing_values;backup=b.clone();row['weight_checks']={}
    for name,fn in combined.items():
     b.copy_(backup);old=fn(a,b,bias);copy=old.clone();b.mul_(.5);mutated=compare(fn(a,b,bias),task.reference.reference(a,b,bias))[0]
     replacement=backup*.25;swapped=compare(fn(a,replacement,bias),task.reference.reference(a,replacement,bias))[0];b.copy_(backup)
     restored=compare(fn(a,b,bias),task.reference.reference(a,b,bias))[0];preserved=torch.equal(old,copy)
     row['weight_checks'][name]={'mutated':mutated,'swapped':swapped,'ABA':restored,'old_output':preserved}
     valid[name]=valid[name] and mutated['passed'] and swapped['passed'] and restored['passed'] and preserved
     if name=='arm:nearest_domain':
      for label,value,scale in [('mutated',mutated,.5),('swapped',swapped,.25),('ABA',restored,1.)]:
       if not value['passed']:row['failure_scenarios'].append({'pattern':'uniform','seed':2026,'weight':label,'scale':scale,'check':value})
    b.copy_(backup);del backup
    row['valid']=valid;row['correct']=valid['arm:original'] and valid['arm:nearest_domain'];assert valid['arm:original']
    original=lambda:arms['original'](*timing_values);selected=lambda:arms['nearest_domain'](*timing_values)
    windows=[]
    for attempt in range(2):
     controls=[normal_pair(original,original) for _ in range(2)];windows.append({'controls':controls,'gate':noise_gate(controls)})
     if windows[-1]['gate']['passed']:break
    row['windows']=windows;row['minimum_gain']=windows[-1]['gate']['minimum_gain'];row['qualified']=windows[-1]['gate']['passed']
    order=spec['candidates'] if phase=='confirm1' else list(reversed(spec['candidates']))
    for name in order:
     if not valid['pool:'+name]:continue
     call=lambda fn=functions[name]:fn(*timing_values);row['candidate_timings'][name]=normal_pair(original,call);row['allocations']['pool:'+name]=allocation(call)
    oracle_id=min(row['candidate_timings'],key=lambda name:row['candidate_timings'][name]['candidate']['median_us'])
    row['pool_oracle']=oracle_id;oracle=lambda:functions[oracle_id](*timing_values)
    row['direct']=None;row['oracle']=None;row['direct_raw']={}
    if row['correct']:
     direct_orders=['forward','reverse'] if phase=='confirm1' else ['reverse','forward']
     for direction in direct_orders:row['direct_raw'][direction]=normal_pair(original,selected) if direction=='forward' else normal_pair(selected,original)
     row['direct']=balanced_result(row['direct_raw']['forward'],row['direct_raw']['reverse'])
     row['oracle']=normal_pair(oracle,selected)
    row['original_vs_oracle']=normal_pair(oracle,original)
    for name,fn in arms.items():
     assert fn.cache[tuple(shape)]==row['prediction']['choices'][name]
     if not valid['arm:'+name]:continue
     fn.cache.clear();torch.cuda.synchronize();start=time.perf_counter_ns();fn(*timing_values);torch.cuda.synchronize()
     row['cold_dispatch'][name]={'first_uncached_fullcall_us_in_warm_process':(time.perf_counter_ns()-start)/1000,'scope':'not coldlibrary/processstartup; compile separate'}
     row['allocations']['arm:'+name]=allocation(lambda fn=fn:fn(*timing_values))
    row['runtime_fallbacks']={p:fn.fallbacks for p,fn in arms.items()}
    timings=list(row['candidate_timings'].values())+[row['original_vs_oracle']]
    row['qualified']=row['qualified'] and all(t['stable'] for t in timings)
    if row['direct']:row['qualified']=row['qualified'] and row['direct']['stable'] and row['oracle']['stable']
    save(work/'report.json',result)
    if phase=='confirm1' and (index==0 or index==6):
     save(root/('first-seen-pair.json' if index==0 else 'first-new-family-pair.json'),{'id':result['id'],'shape':shape,'cohort':item['cohort'],'prediction':row['prediction'],'valid':valid,'direct':row['direct'],'pool_oracle':oracle_id,'report':str(work/'report.json')})
    print('DIRECT',phase,key,item['cohort'],'valid',row['correct'],'speedup',row['direct']['speedup'] if row['direct'] else None,'oracle',oracle_id,flush=True)
   families=sorted({r['family'] for r in result['shapes']});result['scope_decisions']={}
   for family in families:
    rows=[r for r in result['shapes'] if r['family']==family];result['scope_decisions'][family]={'cohort':rows[0]['cohort'],**decide_scope(rows)}
   result['status']='completed';result['qualified']=all(r['qualified'] for r in result['shapes'])
 except Exception:result.update(status='failed',error=traceback.format_exc());raise
 finally:
  result['finished_unix']=time.time();result['load_after']=pci_load_window(spec['pci'],samples=3);save(work/'report.json',result)

def dispatch(root,phase):
 from optimization.jobs import device_slot
 from runner.device_pool import binding_environment,MASKS,scan,choose
 verify(root);selected=load(root/'device-selection.json')['selected'];work=root/phase;work.mkdir(parents=True,exist_ok=True)
 if (work/'intent.json').exists():raise ValueError('existing intent; inspect before any recovery')
 save(work/'intent.json',{'phase':phase,'protocol_sha256':digest(root/'protocol.json'),'predictions_sha256':digest(root/'predictions.json'),'unix':time.time()})
 env=binding_environment(selected);env.update(PYTHONPATH=str(ROOT),TILELANG_DISABLE_CACHE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with device_slot(ROOT/'results/source_optimization'/('.card-'+selected['pci_bus_id'].replace(':','_')+'.lock'),wait_seconds=600):
  devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env={k:v for k,v in env.items() if k not in MASKS},text=True))
  rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10);save(work/'device-admission.json',{'observations':rows,'required_pci':selected['pci_bus_id']})
  command=[sys.executable,'-m','optimization.dispatch_direct_study',str(root),phase,'--worker'];process=run_command(command,work/'process.log',timeout_seconds=900,output_limit_bytes=8*2**20,env=env);save(work/'process.json',{**process,'command':command})
 print(phase,process['status'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['confirm1','confirm2']);p.add_argument('--worker',action='store_true');a=p.parse_args()
 if a.worker:worker(a.root,a.phase)
 else:dispatch(a.root,a.phase)
