"""Bounded segmented numerical diagnosis and dynamic-weight strong-parent confirmation."""
import argparse,json,os,subprocess,sys,time,traceback,math
from pathlib import Path
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest

def load(p):return json.loads(Path(p).read_bytes())
def configure(root):
 import torch
 from runner.device import verify_assigned_device
 from runner.weekly import current_toolchain
 torch.set_num_threads(1);os.sched_setaffinity(0,[16])
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 d=verify_assigned_device();assert d['pci_bus_id']==load(root/'protocol.json')['pci']
 return {'device':d,'toolchain':current_toolchain(),'pid':os.getpid(),'started_unix':time.time()}

def post(p,bias):
 import torch
 c=p.half();d=(c.float()+bias.float()).half();s=torch.nn.functional.silu(d.float())
 return {'C':c,'D':d,'S':s,'Y':s.half()}

def ref_product(a,b):
 import torch
 return torch.mm(a.float(),b.float())

def split_product(a,b,parts):
 import torch
 width=a.shape[1]//parts;out=None
 for i in range(parts):
  chunk=torch.mm(a[:,i*width:(i+1)*width].float(),b[i*width:(i+1)*width,:].float())
  out=chunk if out is None else out+chunk
 return out

def half_neighbors(h):
 """Adjacent finite binary16 encodings; this HIP build lacks half nextafter."""
 import torch
 bits=h.view(torch.int16).to(torch.int32)&65535
 zero=(bits&32767)==0;negative=(bits&32768)!=0
 lower=torch.where(zero,torch.full_like(bits,32769),torch.where(negative,bits+1,bits-1))
 upper=torch.where(zero,torch.ones_like(bits),torch.where(negative,bits-1,bits+1))
 return lower.to(torch.int16).view(torch.float16).float(),upper.to(torch.int16).view(torch.float16).float()

def guarded_product(a,b,stats=None):
 import torch
 from runner.matrix_library import fp16_fp32
 p=fp16_fp32(a,b);h=p.half();q=h.float()
 lower,upper=half_neighbors(h)
 distance=torch.minimum((p-(q+lower)*.5).abs(),(p-(q+upper)*.5).abs())
 # Conservative predeclared 64 eps32*max(abs(P),1) band; no tuning from failures.
 uncertain=distance<=64*torch.finfo(torch.float32).eps*torch.maximum(p.abs(),torch.ones_like(p))
 fallback=bool(uncertain.any().item())
 if stats is not None:stats.append({'fallback':fallback,'flagged_elements':int(uncertain.sum().item()),'elements':p.numel()})
 return ref_product(a,b) if fallback else p

def compare(out,expected):
 import torch
 o=out.detach().cpu();e=expected.detach().cpu()
 # Mirror existing checker half arithmetic exactly, separately report FP32 diagnostics.
 delta=(o-e).abs();bad=delta>.001+.002*e.abs()
 fdelta=(o.float()-e.float()).abs()
 return {'passed':bool(torch.isfinite(o).all() and not bad.any()),'bad':int(bad.sum()),
  'elements':o.numel(),'bad_fraction':float(bad.float().mean()),'max_abs_FP32':float(fdelta.max()),
  'max_abs_official_dtype':float(delta.max()),'mismatched_bits':int((o!=e).sum())},bad

def tensor_digest(t):
 return __import__('hashlib').sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def bits_value(t):
 import torch
 t=t.detach().cpu().reshape(())
 raw=int(t.view(torch.int16 if t.dtype==torch.float16 else torch.int32).item())
 return {'value':float(t),'dtype':str(t.dtype),'bits':raw&((1<<(t.element_size()*8))-1)}

def diagnose(root,work):
 import torch
 from runner.task_registry import get_task_adapter
 from runner.weekly import tensor_hash
 from runner.workload_measure import build_trusted,gemm_witness
 from analysis.projection_precision import exact_dot
 report=configure(root);report.update(status='running',shapes=[])
 task=get_task_adapter('matmul_bias_silu_v1').task
 from runner.matrix_library import fp16_fp32
 try:
  with torch.no_grad():
   for shape in load(root/'protocol.json')['shapes_M_N_K']:
    key='x'.join(map(str,shape));m,n,k=shape;folder=work/key;folder.mkdir(parents=True,exist_ok=True)
    raw,build=build_trusted(ROOT/'kernels/hcu/matrix_product_fp16.py',shape,{'block':256,'threads':256},folder/'raw-native')
    fused,fb=build_trusted(ROOT/'kernels/hcu/matrix_probe_fp16.py',shape,{'block':256,'threads':256},folder/'fused-native')
    row={'shape':shape,'builds':{'raw':build,'fused':fb},'seeds':[]};report['shapes'].append(row)
    products={'reference':ref_product,'half_library':lambda a,b:torch.mm(a,b),
     'mixed_library':fp16_fp32,'native_raw':raw.return_tensor,
     'splitK2':lambda a,b:split_product(a,b,2),'splitK4':lambda a,b:split_product(a,b,4)}
    functions={name:(lambda a,b,bias,fn=fn:post(fn(a,b),bias)['Y']) for name,fn in products.items()}
    functions['native_fused']=fused.return_tensor
    row['rounding']=gemm_witness(shape,functions,task.reference.reference)
    for seed in [17,29,2026]:
     cpu=task.reference.make_inputs({'M':m,'N':n,'K':k,'pattern':'uniform','seed':seed})
     a,b,bias=tuple(x.to('cuda') for x in cpu);p=ref_product(a,b);reference={'P':p,**post(p,bias)}
     expected=task.reference.reference(a,b,bias);assert torch.equal(expected,reference['Y'])
     seedrow={'seed':seed,'input_hash':tensor_hash(*cpu),'input_components':[tensor_digest(x) for x in cpu],'paths':[]};row['seeds'].append(seedrow)
     for name,fn in products.items():
      observed=fn(a,b);stages={**({'P':observed} if observed.dtype==torch.float32 else {}),**post(observed,bias)}
      summary,mask=compare(stages['Y'],expected)
      repeat=fn(a,b);repeated=post(repeat,bias)['Y'];repeat_summary,repeat_mask=compare(repeated,expected)
      stage_summary={}
      for stage,tensor in stages.items():
       ref=reference[stage];dif=(tensor.float()-ref.float()).abs()
       stage_summary[stage]={'sha256':tensor_digest(tensor),'reference_sha256':tensor_digest(ref),'mismatches':int((tensor!=ref).sum()),'max_abs_FP32':float(dif.max()),'dtype':str(tensor.dtype)}
      coords=[tuple(x) for x in mask.nonzero()[:3].tolist()]
      c_coords=(stages['C']!=reference['C']).nonzero()[:1].cpu().tolist()
      coords+=list(map(tuple,c_coords))
      worst=int((stages['Y'].float()-expected.float()).abs().argmax());coords.append((worst//n,worst%n))
      coords=list(dict.fromkeys(coords))[:6]
      points=[];vectors={}
      for index,(r,c) in enumerate(coords):
       ar=cpu[0][r].contiguous();bc=cpu[1][:,c].contiguous()
       oracle=exact_dot((ar.view(torch.int16).to(torch.int32)&65535).tolist(),(bc.view(torch.int16).to(torch.int32)&65535).tolist())
       vectors[str(index)]={'A_row':ar,'B_column':bc,'bias':cpu[2][c],'coordinate':[r,c]}
       points.append({'coordinate':[r,c],'official_failure':bool(mask[r,c]),'repeat_failure':bool(repeat_mask[r,c]),
        'oracle':oracle,'dot_FP64':float(torch.dot(ar.double(),bc.double())),
        'reference':{s:bits_value(t[r,c]) for s,t in reference.items()},
        'observed':{s:bits_value(t[r,c]) for s,t in stages.items()}})
      stem=folder/(name+'-seed'+str(seed))
      torch.save({'Y':stages['Y'].cpu(),'reference_Y':expected.cpu(),'coordinate_vectors':vectors},stem.with_suffix('.pt'))
      # Injection through saved C exactly reproduces the observed postprocessing.
      injected=post(stages['C'],bias)['Y']
      info={'name':name,'summary':summary,'repeat_summary':repeat_summary,'repeat_Y_exact':torch.equal(stages['Y'],repeated),
       'repeat_mask_exact':torch.equal(mask,repeat_mask),'C_injection_Y_exact':torch.equal(injected,stages['Y']),
       'stages':stage_summary,'points':points,'tensor_file':str(stem.with_suffix('.pt')),'tensor_sha256':digest(stem.with_suffix('.pt')),
       'P_observability':'unobservable before FP16 output' if name=='half_library' else 'FP32 product captured'}
      if name=='native_raw':
       original=fused.return_tensor(a,b,bias);fs,fmask=compare(original,expected)
       info['original_fused']={'against_reference':fs,'against_reconstruction':compare(stages['Y'],original)[0],
        'failure_mask_equal':torch.equal(fmask,mask),'Y_sha256':tensor_digest(original)}
       torch.save(original.cpu(),folder/('native-fused-seed'+str(seed)+'.pt'))
      seedrow['paths'].append(info);save(stem.with_suffix('.json'),info)
      save(work/'report.json',report)
      print('DIAG',key,seed,name,summary['bad'],summary['max_abs_FP32'],flush=True)
     del a,b,bias,p,reference,cpu
   report['status']='completed'
 except Exception:report.update(status='failed',error=traceback.format_exc());raise
 finally:
  report['finished_unix']=time.time();save(work/'report.json',report)

def calls_for(shape,work):
 from runner.workload_measure import build_trusted
 from kernels.hcu.projection_dispatch_fp16 import half_output
 late,_=build_trusted(ROOT/'kernels/hcu/matmul_lifecycle_fp16.py',shape,{'block':256,'threads':256},work/'late256')
 dispatch,_=build_trusted(ROOT/'kernels/hcu/projection_dispatch_fp16.py',shape,{'block':256,'threads':256},work/'dispatch')
 calls={'late256':late.return_tensor,'half_output':half_output,'strong_dispatch':dispatch.return_tensor,
 'fp32_eager':lambda a,b,bias:post(ref_product(a,b),bias)['Y']}
 for parts in [2,4]:calls['splitK'+str(parts)]=lambda a,b,bias,parts=parts:post(split_product(a,b,parts),bias)['Y']
 calls['guard64']=lambda a,b,bias:post(guarded_product(a,b),bias)['Y']
 return calls

def screen(root,work,confirmation=False):
 import torch
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 from runner.workload_measure import gemm_witness,normal_pair,allocation
 from runner.workload_protocol import noise_gate
 from optimization.evidence_confirmation import assess
 report=configure(root);report.update(status='running',shapes=[],correctness=False,qualified=False)
 task=get_task_adapter('matmul_bias_silu_v1').task
 try:
  with torch.no_grad():
   for shape in load(root/'protocol.json')['shapes_M_N_K']:
    key='x'.join(map(str,shape));m,n,k=shape;folder=work/key;folder.mkdir(parents=True,exist_ok=True)
    functions=calls_for(shape,folder)
    if confirmation:functions={x:functions[x] for x in ['late256','half_output','strong_dispatch','fp32_eager']}
    row={'shape':shape,'checks':[],'inputs':[]};report['shapes'].append(row)
    timing_values=None
    for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
     cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed})
     args=tuple(x.to('cuda') for x in cpu);row['inputs'].append({'pattern':pattern,'seed':seed,'sha256':tensor_hash(*cpu)})
     for name,fn in functions.items():
      row['checks'].append({'arm':name,'pattern':pattern,'seed':seed,**check_call(task,fn,args,atol=task.atol,rtol=task.rtol)})
      if seed==2026:row['checks'].append({'arm':name,'lifecycle':True,**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
     if seed==2026:timing_values=args
    row['rounding']=gemm_witness(shape,functions,task.reference.reference)
    valid={name:all(c['status']=='provisional_pass' for c in row['checks'] if c['arm']==name) and all(v['implementations'][name]['exact_pass'] for v in row['rounding'].values()) for name in functions}
    a,b,bias=timing_values;original=b.clone();weight_checks={}
    for name,fn in functions.items():
     if not valid[name]:continue
     b.copy_(original);old=fn(a,b,bias);snapshot=old.clone();b.mul_(.5);new=fn(a,b,bias);expected=task.reference.reference(a,b,bias)
     inplace=compare(new,expected)[0]['passed'];old_ok=torch.equal(old,snapshot)
     b.copy_(original);replacement=original*.25;swapped=fn(a,replacement,bias);replacement_ok=compare(swapped,task.reference.reference(a,replacement,bias))[0]['passed']
     restored=fn(a,b,bias);restored_ok=compare(restored,task.reference.reference(a,b,bias))[0]['passed']
     weight_checks[name]={'mutated':inplace,'swapped':replacement_ok,'ABA_restored':restored_ok,'old_output_unchanged':old_ok}
     valid[name]=valid[name] and all(weight_checks[name].values())
    b.copy_(original);del original
    row.update(valid=valid,weight_checks=weight_checks,timings={},allocations={})
    base=lambda:functions['strong_dispatch'](*timing_values)
    windows=[]
    for attempt in range(2):
     controls=[normal_pair(base,base) for _ in range(2)];windows.append({'controls':controls,'gate':noise_gate(controls)})
     if windows[-1]['gate']['passed']:break
    row['windows']=windows
    for name,fn in functions.items():
     if not valid[name]:continue
     call=lambda fn=fn:fn(*timing_values)
     row['timings'][name]=normal_pair(base,call)
     row['allocations'][name]=allocation(call)
    row['guard_decision']=[]
    if 'guard64' in functions:guarded_product(a,b,row['guard_decision'])
    if confirmation:
     # Fixed late256 is historical comparison; decision is a new parent, not model gain.
     row['timing']=normal_pair(lambda:functions['late256'](*timing_values),base)
     row['qualified']=windows[-1]['gate']['passed'] and row['timing']['stable']
    else:row['qualified']=windows[-1]['gate']['passed']
    save(work/'report.json',report)
    print('SCREEN',key,valid,{x:round(v['candidate']['median_us'],3) for x,v in row['timings'].items()},flush=True)
   report['correctness']=all(r['valid']['strong_dispatch'] for r in report['shapes']);report['qualified']=report['correctness'] and all(r['qualified'] for r in report['shapes'])
   if confirmation:report['decision_vs_historical_late256']=assess(report)
   report['status']='completed'
 except Exception:report.update(status='failed',error=traceback.format_exc());raise
 finally:
  report['finished_unix']=time.time();save(work/'report.json',report)

def dispatch(root,phase):
 from runner.device_pool import binding_environment,MASKS,scan,choose
 from optimization.jobs import device_slot
 selected=load(root/'device-selection.json')['selected'];work=root/phase
 work.mkdir(parents=True,exist_ok=True)
 if (work/'intent.json').exists():raise ValueError('existing intent: inspect receipt, do not duplicate')
 frozen=load(root/'implementation-freeze.json')
 for name,sha in frozen['files'].items():assert digest(ROOT/name)==sha,name
 save(work/'intent.json',{'phase':phase,'unix':time.time(),'implementation':digest(root/'implementation-freeze.json')})
 env=binding_environment(selected);env.update(PYTHONPATH=str(ROOT),TILELANG_DISABLE_CACHE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 lock=ROOT/'results/source_optimization'/('.card-'+selected['pci_bus_id'].replace(':','_')+'.lock')
 with device_slot(lock,wait_seconds=600):
  unmasked={k:v for k,v in env.items() if k not in MASKS}
  devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env=unmasked,text=True,cwd=ROOT))
  rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
  save(work/'device-admission.json',{'observations':rows,'required_pci':selected['pci_bus_id']})
  command=[sys.executable,'-m','optimization.projection_precision_study',str(root),phase,'--worker']
  result=run_command(command,work/'process.log',timeout_seconds=900,output_limit_bytes=8*2**20,env=env)
  save(work/'process.json',{**result,'command':command})
 print(phase,result['status'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['diagnostic','screen','screen-recovery1','confirm1','confirm2']);p.add_argument('--worker',action='store_true');args=p.parse_args()
 if not args.worker:dispatch(args.root,args.phase)
 elif args.phase=='diagnostic':diagnose(args.root,args.root/args.phase)
 else:screen(args.root,args.root/args.phase,args.phase.startswith('confirm'))
