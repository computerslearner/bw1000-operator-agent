"""Trusted tiny API probes; never target solutions or model successes."""
import argparse,json,sys,subprocess,time,traceback,hashlib,os
from pathlib import Path
from runner.process import save,run_command
from runner.contract import ROOT
from runner.observation import digest

def run(root):
 from runner.device_pool import binding_environment
 selected=json.loads((root/'device-selection.json').read_bytes())['selected'];env=binding_environment(selected);env.update(PYTHONPATH=str(ROOT))
 variants=[('buffer_valid',128,False,False,False),('scalar_invalid',128,True,False,False),('layout_short',33,False,False,False),('attr_invalid',128,False,True,False),('attr_explicit',128,False,True,True),('attr_primfunc',128,False,False,False),('import_primfunc',128,False,False,False),('import_kernel',128,False,False,False),('import_kernel_terminated',128,False,False,False)]
 rows=[]
 for name,n,scalar,attr,explicit in variants:
  work=root/'api-probes'/name;work.mkdir(parents=True,exist_ok=True)
  if (work/'result.json').exists():rows.append(json.loads((work/'result.json').read_bytes()));continue
  body="import torch,tilelang\nimport tilelang.language as T\nfrom runner.device import verify_assigned_device\nfrom runner.process import save\nfrom pathlib import Path\nimport json\nD=verify_assigned_device()\n@T.prim_func\ndef probe(X:T.Tensor((2,NVAL),'float32'),Y:T.Tensor((2,1),'float32')):\n    with T.Kernel(2,threads=128) as row:\nBODY\narch=torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]\nk=tilelang.compile(probe,target={'kind':'hcu','mcpu':arch})\nx=torch.arange(2*NVAL,dtype=torch.float32,device='cuda').reshape(2,NVAL)/32\ny=torch.full((2,1),float('nan'),dtype=torch.float32,device='cuda');old=x.clone()\nk(x,y);torch.cuda.synchronize();expected=x.sum(-1,keepdim=True)\nassert torch.equal(y,expected) and torch.equal(x,old)\nprint('API_RESULT='+json.dumps({'passed':True,'observed':y.cpu().tolist(),'expected':expected.cpu().tolist(),'device':D,'arch':arch,'tilelang':tilelang.__version__,'torch':torch.__version__,'hip':torch.version.hip}))\nPath(__file__).with_suffix('.hip').write_text(k.get_kernel_source())\n"
  indent='        ';lines=[]
  if explicit:lines.append(indent+'with T.sblock("generic_probe"):');indent+='    '
  if attr:lines.append(indent+'T.sblock_attr({"generic_probe":1})')
  lines += [indent+"partial=T.alloc_fragment((NVAL,), 'float32')",indent+"acc=T.alloc_fragment((1,), 'float32')",indent+'for i in T.Parallel(NVAL):',indent+'    partial[i]=X[row,i]',indent+('T.reduce_sum(partial,Y[row,0],dim=0,clear=True)' if scalar else 'T.reduce_sum(partial,acc,dim=0,clear=True)'),indent+'Y[row,0]=acc[0]']
  if name=='import_kernel':lines.insert(0,indent+'T.import_source("// generic helper")')
  if name=='import_kernel_terminated':lines.insert(0,indent+'T.import_source("/* generic helper */\\n")')
  if name=='attr_primfunc':body=body.replace('    with T.Kernel','    T.sblock_attr({"generic_probe":1})\n    with T.Kernel')
  if name=='import_primfunc':body=body.replace('    with T.Kernel','    T.import_source("// generic helper")\n    with T.Kernel')
  source=body.replace('BODY','\n'.join(lines)).replace('NVAL',str(n));file=work/'probe.py';file.write_text(source)
  result=run_command([sys.executable,str(file)],work/'process.log',timeout_seconds=150,output_limit_bytes=2**20,env=env)
  text=(work/'process.log').read_text(errors='replace');proof=[json.loads(l.split('=',1)[1]) for l in text.splitlines() if l.startswith('API_RESULT=')]
  row={'name':name,'extent':n,'threads':128,'source_sha256':digest(file),'process':result,'result':proof[0] if proof else None,'causal_lines':[l for l in text.splitlines() if any(k in l for k in ('Error:','error:','no available layout'))][-6:]};save(work/'result.json',row);rows.append(row)
 save(root/'api-probes-final.json',{'rows':rows,'toolchain_originals_unchanged':True,'scope':'generic2-row FP32 checksum, not operator implementations; no model calls or performance claims','script_sha256':digest(Path(__file__))})
 print(json.dumps(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root.resolve())
