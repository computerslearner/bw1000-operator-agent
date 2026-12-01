"""Evaluation-only sparse witnesses over exported device objects, never model source."""
import argparse,json
from pathlib import Path

def evaluate(package,hidden=False):
 import torch
 from runner.device_package import LaunchGraph
 from runner.device import verify_assigned_device
 data=json.loads(package.read_bytes());rows=[];torch.set_num_threads(1)
 for key,item in data['cases'].items():
  n=item['shape'][1];graph=LaunchGraph(item['graph'],item['io'])
  positions=[p for p in [0,127,128,255,256] if p<n]
  if hidden:positions=[p for p in [1,63,129,n-2] if 0<=p<n]
  for p in positions:
   x=torch.zeros((1,n),dtype=torch.float16,device='cuda');x[0,p]=1;before=x.clone();values=[]
   for repeat in range(2):
    out=torch.full((1,1),float('nan'),dtype=torch.float32,device='cuda');graph(x,out);torch.cuda.synchronize();values.append(float(out.item()))
   okay=all(v==1.0 for v in values) and torch.equal(x,before)
   rows.append({'shape':[1,n],'nonzero':[0,p],'input_value':1.0,'all_other_inputs':0.0,'reference':1.0,'candidate':values,'passed':okay,'input_unchanged':torch.equal(x,before),'actual_device_launches':2*len(item['graph']['calls']),'inference':'one-hot coefficient observation, not a static proof of every access'})
 failed=[r for r in rows if not r['passed']]
 return {'rows':rows,'passed':bool(rows) and not failed,'device':verify_assigned_device(),'mode':'hidden_evaluation_only' if hidden else 'visible_development','first_failure':failed[0] if failed else None,'execution':'hipModuleLaunchKernel of candidate device package'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--hidden',action='store_true');a=p.parse_args();print('COUNTEREXAMPLE_RESULT='+json.dumps(evaluate(a.package,a.hidden)),flush=True)
