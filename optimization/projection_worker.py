"""Container-only complete-call evaluator for dynamic and explicit immutable-weight contracts."""
import argparse,json,math,os,time,traceback
from pathlib import Path
from runner.contract import ROOT
from runner.process import save
from runner.observation import digest
from optimization.open_projection import verify,load,break_even

class PreparedWeight:
 def __init__(self,source):
  self.source=source;self.version=source._version;self.pointer=source.data_ptr();self.tensor=source.float()
 def get(self):
  if self.source._version!=self.version or self.source.data_ptr()!=self.pointer:raise ValueError('prepared weight invalidated; explicitly prepare again')
  return self.tensor

def prepare(source):return PreparedWeight(source)

def invoke(kernel,condition,args,prepared=None):
 a,b,bias=args
 return kernel.return_tensor(a,prepared.get() if prepared is not None else b,bias)

def main(root,condition,cid,work,phase):
 import torch
 from runner.device import verify_assigned_device
 from runner.task_registry import get_task_adapter
 from runner.weekly import check_call,check_lifecycle,tensor_hash,current_toolchain
 from runner.workload_measure import build_trusted,normal_pair,allocation,gemm_witness
 from runner.workload_protocol import noise_gate
 from runner.environment import pci_load_window
 from optimization.candidates import CandidateStore
 from optimization.evidence_confirmation import assess
 spec=verify(root);device=verify_assigned_device();assert device['pci_bus_id']==spec['pci']
 os.sched_setaffinity(0,[16]);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 store=CandidateStore();parent=store.load(spec['parent']['candidate_id']);candidate=store.load(cid);task=get_task_adapter('matmul_bias_silu_v1').task;path=work/'report.json'
 report={'condition':condition,'candidate_id':cid,'parent_id':parent.id,'device':device,'protocol_sha256':digest(root/'protocol.json'),'shapes':[],'correctness':False,'qualified':False,'phase':phase,'started_unix':time.time(),'toolchain':current_toolchain(),'load_before':pci_load_window(spec['pci'],samples=3)}
 if phase=='measure':save(path,report)
 started=time.perf_counter()
 try:
  with torch.no_grad():
   for shape in (spec['shapes_M_N_K'][1:] if phase=='profile' else spec['shapes_M_N_K']):
    shape_key='x'.join(map(str,shape));row={'shape':shape,'checks':[],'inputs':[],'compiled':{},'compile':'started'};report['shapes'].append(row)
    kernels={};compile_start=time.perf_counter()
    for name,item in [('parent',parent),('candidate',candidate)]:
     if name=='candidate' and cid==parent.id:kernels[name]=kernels['parent'];row['compiled'][name]={'reuse':'identical source within same process'};continue
     source=item.directory/'source'/item.manifest['entry'];kernel,records=build_trusted(source,shape,spec['parent']['plan'],work/'compiled'/shape_key/name)
     kernels[name]=kernel;row['compiled'][name]={'records':records,'source_sha256':digest(source),'manifest_sha256':item.manifest_sha256}
    row['compile']='passed';row['compile_seconds']=time.perf_counter()-compile_start
    if phase=='profile':
     from runner.profile import TraceControl
     values=tuple(x.to('cuda') for x in task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':2026}));prep=prepare(values[1]) if condition=='prepared' else None
     fn=lambda:invoke(kernels['candidate'],condition,values,prep)
     for _ in range(3):fn()
     torch.cuda.synchronize();control=TraceControl();control.start('open03-'+condition)
     try:
      for _ in range(3):fn()
      torch.cuda.synchronize()
     finally:control.stop()
     save(work/'capture.json',{'shape_M_N_K':shape,'dtype_A_bias_output':'float16','dtype_B_argument':'float32' if condition=='prepared' else 'float16','original_B_dtype':'float16','condition':condition,'calls':3,'warmup_calls':3,'gated':True,'device':device,'input_hash':tensor_hash(*(v.cpu() for v in values)),'candidate_id':cid,'source_manifest_sha256':candidate.manifest_sha256,'normal_timing':False,'prepared_snapshot_resident_bytes':prep.tensor.numel()*4 if prep else 0});return
    functions={}
    for name,kernel in kernels.items():
     def checked(*args,kernel=kernel):return invoke(kernel,condition,args,prepare(args[1]) if condition=='prepared' else None)
     functions[name]=checked
    functions['contract']=task.reference.reference
    timing_values=None
    for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
     cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed});values=tuple(v.to('cuda') for v in cpu);row['inputs'].append({'pattern':pattern,'seed':seed,'hash':tensor_hash(*cpu)})
     for name,fn in functions.items():
      row['checks'].append({'arm':name,'pattern':pattern,'seed':seed,**check_call(task,fn,values,atol=task.atol,rtol=task.rtol)})
      if seed==2026:row['checks'].append({'arm':name,'lifecycle':True,**check_lifecycle(task,fn,values,atol=task.atol,rtol=task.rtol)})
     if seed==2026:timing_values=values
     del cpu
    row['rounding']=gemm_witness(shape,functions,task.reference.reference)
    # Explicit ABA/same-storage mutation probe, beyond nonmutation checks.
    a,b,bias=timing_values;original=b.clone();weight_checks=[]
    for name,fn in functions.items():
     b.copy_(original);old=fn(a,b,bias);old_copy=old.clone();b.mul_(.5);new=fn(a,b,bias);expected=task.reference.reference(a,b,bias)
     good=torch.allclose(new,expected,atol=task.atol,rtol=task.rtol) and torch.equal(old,old_copy)
     weight_checks.append({'arm':name,'inplace_changed_weight_and_old_output':bool(good)})
    b.copy_(original);del original
    row['weight_checks']=weight_checks
    invalidation=[]
    if condition=='prepared':
     handle=prepare(b);b.add_(.0001)
     try:handle.get();rejected=False
     except ValueError:rejected=True
     b.sub_(.0001)
     # restore exact original timing bytes after mutation probe (no float round-trip assumption).
     regenerated=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':'uniform','seed':2026});b.copy_(regenerated[1]);del regenerated
     other=b.clone();other.mul_(.5);fresh=prepare(other)
     for name,kernel in kernels.items():
      output=invoke(kernel,condition,(a,other,bias),fresh);expected=task.reference.reference(a,other,bias)
      invalidation.append({'arm':name,'stale_source_rejected':rejected,'swapped_weight_reprepared_correct':bool(torch.allclose(output,expected,atol=task.atol,rtol=task.rtol))})
     del other,fresh,handle
    row['invalidation']=invalidation
    row['valid']=all(c['status']=='provisional_pass' for c in row['checks']) and all(v['exact_pass'] for w in row['rounding'].values() for v in w['implementations'].values()) and all(c['inplace_changed_weight_and_old_output'] for c in weight_checks) and all(c['stale_source_rejected'] and c['swapped_weight_reprepared_correct'] for c in invalidation)
    if not row['valid']:save(path,report);continue
    values=timing_values;prepared=prepare(values[1]) if condition=='prepared' else None
    calls={name:(lambda kernel=kernel:invoke(kernel,condition,values,prepared)) for name,kernel in kernels.items()}
    base=calls['parent'];windows=[]
    for i in range(2):
     controls=[normal_pair(base,base) for _ in range(2)];windows.append({'controls':controls,'gate':noise_gate(controls)})
     if windows[-1]['gate']['passed']:break
    row['windows']=windows;row['timing']=normal_pair(base,calls['candidate']);row['qualified']=windows[-1]['gate']['passed'] and row['timing']['stable'];row['allocations']={name:allocation(fn) for name,fn in calls.items()}
    if condition=='prepared':
     def preparation_call():return prepare(values[1]).tensor
     row['preparation']=normal_pair(preparation_call,preparation_call);row['prepare_allocation']=allocation(preparation_call)
     row['residency']={'source_fp16_bytes':values[1].numel()*2,'prepared_fp32_bytes':prepared.tensor.numel()*4,'combined_retained_weight_bytes':values[1].numel()*6,'source_retention':'strong source reference for version invalidation; common to both arms','same_prepared_object_both_arms':True}
     dynamic=lambda:invoke(kernels['parent'],'dynamic',values)
     row['dynamic_vs_prepared']=normal_pair(dynamic,base);row['reuse']=[]
     for repeats in spec['contract']['reuse_R']:
      def run_dynamic():
       out=None
       for _ in range(repeats):out=invoke(kernels['parent'],'dynamic',values)
       return out
      def run_prepared(name):
       snapshot=prepare(values[1]);out=None
       for _ in range(repeats):out=invoke(kernels[name],condition,values,snapshot)
       return out
      pair=normal_pair(run_dynamic,lambda:run_prepared('parent'));model_pair=normal_pair(lambda:run_prepared('parent'),lambda:run_prepared('candidate'))
      row['reuse'].append({'R':repeats,'dynamic_vs_equal_prepared_parent':pair,'equal_prepared_parent_vs_model_patch':model_pair,'scope':'preparation+R complete invocations+final sync; preceding loop output stays live during next call'})
     prep_us=row['preparation']['reference']['median_us'];dynamic_us=row['dynamic_vs_prepared']['reference']['median_us'];steady_us=row['dynamic_vs_prepared']['candidate']['median_us']
     row['break_even']={'estimated_R':break_even(prep_us,steady_us,dynamic_us),'formula':'minimum integerR such that P+R*S<R*D; R=floor(P/(D-S))+1 ifD>S','preparation_us':prep_us,'dynamic_us':dynamic_us,'steady_us':steady_us,'empirical_first_measured_R':next((v['R'] for v in row['reuse'] if v['dynamic_vs_equal_prepared_parent']['speedup']>1),None)}
    save(path,report)
   report['correctness']=len(report['shapes'])==2 and all(r.get('valid',False) for r in report['shapes']);report['qualified']=report['correctness'] and all(r.get('qualified',False) for r in report['shapes'])
   report['candidate_geomean_us']=math.prod(r['timing']['candidate']['median_us'] for r in report['shapes'])**.5 if report['qualified'] else None
   report['decision']=assess(report)
 except Exception:
  report['error']=traceback.format_exc();report['status']='failed'
 finally:
  if phase=='measure':
   report['seconds']=time.perf_counter()-started;report['load_after']=pci_load_window(spec['pci'],samples=3);save(path,report)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('condition',choices=['dynamic','prepared']);p.add_argument('cid');p.add_argument('work',type=Path);p.add_argument('--phase',default='measure');a=p.parse_args();main(a.root,a.condition,a.cid,a.work,a.phase)
