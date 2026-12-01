"""Pre-registered paired planning factor study through normal generation engines."""
import argparse,json,os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runner.contract import ROOT
from runner.process import save,run_command
from runner.observation import digest

def load(p):return json.loads(Path(p).read_bytes())
def worker(root,key):
 from optimization.generation_reliability import run_trial
 spec=load(root/'protocol.json');job=next(j for p in spec['pairs'] for j in p['jobs'] if j['key']==key)
 run_trial(root,'trials',job)

def run(root):
 from runner.device_pool import binding_environment
 spec=load(root/'protocol.json');freeze=load(root/'freeze.json')
 assert digest(root/'protocol.json')==freeze['protocol_sha256']
 for name,expected in freeze['source_hashes'].items():assert digest(ROOT/name)==expected,name
 env=binding_environment(load(root/'device-selection.json')['selected']);env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 def pair(p):
  for job in p['jobs']:
   w=root/'trials'/job['key'];w.mkdir(parents=True,exist_ok=True)
   if (w/'process.json').exists():
    assert load(w/'process.json')['status']=='passed';continue
   if (w/'intent.json').exists():raise RuntimeError('unknown trial intent, no redispatch: '+job['key'])
   save(w/'intent.json',{'job':job,'freeze_sha256':digest(root/'freeze.json'),'unix':time.time()})
   command=[sys.executable,'-m','optimization.generation_planning_study',str(root),'--worker',job['key']]
   result=run_command(command,w/'process.log',timeout_seconds=4800,output_limit_bytes=8*2**20,env=env)
   save(w/'process.json',{**result,'command':command});print(job['key'],result['status'],flush=True)
   if result['status']!='passed':raise RuntimeError('trial infrastructure failure: '+job['key'])
 with ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(pair,p) for p in spec['pairs']]
  for future in futures:future.result()
 print('PAIRED_STUDY_COMPLETED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--worker');a=p.parse_args()
 if a.worker:worker(a.root.resolve(),a.worker)
 else:run(a.root.resolve())
