"""Observable trusted native/library precision probes; no model-generated code."""
import argparse,ctypes as C,json,os,subprocess,sys
from pathlib import Path
from runner.contract import ROOT
from runner.process import save
from runner.observation import digest

def run(root):
 from runner.device_pool import binding_environment,MASKS,scan,choose
 selected=json.loads((root/'device-selection.json').read_bytes())['selected'];os.environ.update(binding_environment(selected))
 from optimization.jobs import device_slot
 with device_slot(ROOT/'results/source_optimization'/('.card-'+selected['pci_bus_id'].replace(':','_')+'.lock'),wait_seconds=600):
  env={k:v for k,v in os.environ.items() if k not in MASKS};devices=json.loads(subprocess.check_output([sys.executable,'-m','runner.device_pool','--enumerate'],env=env,cwd=ROOT,text=True));rows=scan(devices,samples=5);choose([r if r['pci_bus_id']==selected['pci_bus_id'] else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10);save(root/'capability/device-admission.json',{'observations':rows,'required_pci':selected['pci_bus_id']})
  import torch
  from runner.device import verify_assigned_device
  from optimization.device_export import device_image
  device=verify_assigned_device();torch.set_num_threads(1);os.sched_setaffinity(0,[16]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
  folder=root/'capability';native=[]
  for mode in [0,1,2]:
   work=folder/('mode'+str(mode));compile=json.loads((work/'compile.json').read_bytes());row={'mode':mode,'frontend_and_target_compile':compile['status'],'runtime':False}
   if compile['status']=='passed':
    (work/'probe.hsaco').write_bytes(device_image((work/'probe.bundle').read_bytes()));(work/'disassembly.txt').write_bytes((work/'probe.s').read_bytes())
    row['ISA_evidence']='compiler device assembly from exact same source/target; raw hsaco and native disassembler outputs retained separately'
    row['ISA_lines']=[s for s in (work/'disassembly.txt').read_text().splitlines() if 'mmac' in s or 'mfma' in s]
    lib=C.CDLL(str(work/'probe.so'));launch=lib.launch_probe;launch.argtypes=[C.c_void_p]*4+[C.c_int,C.c_void_p];cases=[]
    for label,av,bv,cv,loops in [('positive',1.,1.,0.,1),('negative',.5,-.25,2.,7),('accumulation',1.,1/64,2048.,128)]:
     a=torch.full((64,4),av,device='cuda',dtype=torch.float16);b=torch.full_like(a,bv);initial=torch.full((64,4),cv,device='cuda',dtype=torch.float32);out=torch.full_like(initial,float('nan'))
     status=launch(a.data_ptr(),b.data_ptr(),initial.data_ptr(),out.data_ptr(),loops,torch.cuda.current_stream().cuda_stream);torch.cuda.synchronize();expected=initial+16*av*bv*loops;half=initial.half()
     for _ in range(loops):half=(half.float()+16*av*bv).half()
     passed=status==0 and torch.equal(out,expected);torch.save({'a':a.cpu(),'b':b.cpu(),'initial':initial.cpu(),'output':out.cpu(),'expected':expected.cpu(),'fp16_control':half.cpu()},work/(label+'.pt'))
     cases.append({'label':label,'loops':loops,'status':status,'all_outputs_exact':passed,'observed_first':out.flatten()[0].item(),'expected_first':expected.flatten()[0].item(),'fp16_control':half.flatten()[0].item(),'distinguishes_FP16_FP32':not torch.equal(out,half.float())})
    row.update(runtime=all(c['all_outputs_exact'] for c in cases),cases=cases,output_bytes_observed=1024)
   native.append(row)
  lib=C.CDLL(str(folder/'mode1/probe.so'));handle=C.c_void_p();assert lib.create_gemm(C.byref(handle))==0
  gemm=lib.mixed_gemm;gemm.argtypes=[C.c_void_p]*4+[C.c_int]*3+[C.c_void_p,C.c_uint]
  def product(a,b,flag):
   m,k=a.shape;n=b.shape[1];out=torch.full((m,n),float('nan'),device=a.device,dtype=torch.float32);status=gemm(handle,a.data_ptr(),b.data_ptr(),out.data_ptr(),m,n,k,torch.cuda.current_stream().cuda_stream,flag)
   if status:raise ValueError('rocblas_gemm_ex status '+str(status))
   return out
  from runner.task_registry import get_task_adapter
  from runner.weekly import check_call,check_lifecycle,tensor_hash
  from runner.workload_measure import gemm_witness
  task=get_task_adapter('matmul_bias_silu_v1').task;library=[]
  with torch.no_grad():
   for flag in [0,4]:
    row={'flags':flag,'A_B_dtype':'FP16','C_D_compute':'FP32','API':'rocblas_gemm_ex','ISA':'library internal unknown','checks':[],'shapes':[]}
    def call(a,b,bias):return torch.nn.functional.silu((product(a,b,flag).half().float()+bias.float()).half().float()).half()
    try:
     a=torch.ones((16,4096),device='cuda',dtype=torch.float16);b=torch.full((4096,16),1/16,device='cuda',dtype=torch.float16);b[0,:]=2048;output=product(a,b,flag);expected=2048+4095/16;torch.cuda.synchronize();half=torch.full_like(output,2048,dtype=torch.float16)
     for _ in range(4095):half=(half.float()+1/16).half()
     row['accumulation_witness']={'output_first':output[0,0].item(),'expected_FP32':expected,'FP16_step_control':half[0,0].item(),'all_exact':bool(torch.all(output==expected)),'distinguishes':output[0,0].item()!=half[0,0].item()};torch.save({'a':a.cpu(),'b':b.cpu(),'output':output.cpu(),'fp16_control':half.cpu()},folder/('library-flag'+str(flag)+'-accum.pt'))
     for shape in [[16,16,32],[1,18944,3584],[128,18944,3584]]:
      for pattern,seed in [('uniform',17),('uniform',29),('uniform',2026),('zeros',0),('tail_probe',0)]:
       cpu=task.reference.make_inputs(dict(zip(task.dimensions,shape))|{'pattern':pattern,'seed':seed});args=tuple(x.to('cuda') for x in cpu);row['checks'].append({'shape':shape,'pattern':pattern,'seed':seed,'input_hash':tensor_hash(*cpu),**check_call(task,call,args,atol=task.atol,rtol=task.rtol)})
       if seed==2026:row['checks'].append({'shape':shape,'lifecycle':True,**check_lifecycle(task,call,args,atol=task.atol,rtol=task.rtol)})
      row['shapes'].append({'shape':shape,'rounding':gemm_witness(shape,{'library':call},task.reference.reference)})
     row['contract_pass']=row['accumulation_witness']['all_exact'] and all(c['status']=='provisional_pass' for c in row['checks']) and all(x['implementations']['library']['exact_pass'] for s in row['shapes'] for x in s['rounding'].values())
    except Exception as e:row.update(contract_pass=False,error=type(e).__name__+': '+str(e))
    library.append(row);save(folder/'library-progress.json',{'rows':library})
  lib.destroy_gemm(handle);save(folder/'capability-results.json',{'device':device,'native':native,'library':library,'causal_information_comparison':False,'scope':'developer probes, not model optimization success','source_sha256':digest(ROOT/'scripts/probe_matrix_path.cpp')});print(json.dumps({'native':[(r['mode'],r['frontend_and_target_compile'],r['runtime']) for r in native],'library':[(r['flags'],r['contract_pass']) for r in library]}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root.resolve())
