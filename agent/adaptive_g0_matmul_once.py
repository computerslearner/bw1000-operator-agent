"""One authorized adaptive-03 MatMul L02 G0 reference and self-control."""
import argparse,json,os,time
from pathlib import Path
from agent.generation import read
from agent.matrix_sweep import freeze
from agent.source_scoring import bound
from runner.device import verify_assigned_device
if __package__:
 from . import adaptive_scope as scope,adaptive_development as engine
 from .cooperative_cost import Ledger
else:
 import adaptive_scope as scope,adaptive_development as engine
 from cooperative_cost import Ledger

def run(root):
 plan=read(root/'plan.json');cfg=read(bound(plan['config']));os.environ['HLK_ADAPTIVE_TARGETS']=plan['target_registry_json']
 spec=next(x for x in plan['cases'] if x['task']=='matmul_v1' and x['shape']=='L02');device=verify_assigned_device()
 if device['pci_bus_id']!='0000:86:00.0':raise ValueError('MatMul G0 must stay on 86:00.0')
 manifest=read(bound(spec['manifest']));engine.source_identity(spec,manifest)
 t,entry=engine.frozen(bound(plan['release']),'matmul_v1');t.target='L02';t.out=root/'matmul_v1';t.pci=device['pci_bus_id'];t.g0=spec['g0'];t.parent=t.store.load(t.g0);t.base=read(bound(manifest['baseline']))
 t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape'];t.state['spec']['baseline']=manifest['baseline'];t.state['candidates']={}
 t.out.mkdir(parents=True,exist_ok=True);(t.out/'admissions').mkdir(parents=True,exist_ok=True)
 script_sha=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest();work=t.out/f'G0-final-matmul4-{script_sha[:8]}'
 if work.exists():raise ValueError('MatMul G0-final exists; refusing retry')
 ledger=Ledger(root/'cost.jsonl');ledger.context=dict(task=t.task,shape=t.target)
 try:
  with scope.ScopedContainers(t.task,t.target),ledger.instrument():
   from agent.body_acceptance import start
   start(t,device,work)
   proof=t.state['candidates'][t.g0]['evaluation'];report=read(bound(proof));engine.check_scope(report,t.target)
   if report.get('status')!='provisional_pass' or report.get('source_candidate_id')!=t.g0 or report.get('device')!=device:raise RuntimeError('G0 report/status/identity mismatch')
   t.base=report;t.state['spec']['baseline']=proof
   pkg,graphs=engine.package(t,t.g0,report);t.state['candidates'][t.g0]=dict(evaluation=proof)
   controls=[engine.paired(t,work/f'control-{i}',f'control-{i}',t.g0,t.g0,ledger) for i in (1,2)]
  result=dict(status='provisional_pass',device=device,source_candidate_id=t.g0,source_hash=report['source_hash'],task_hash=report['task_hash'],inputs=report['inputs'],timing_scope=report['timing_scope'],evaluation=proof,report=report,controls=controls,graph=read(pkg)['cases']['1024x1024x1024']['graph'],target_registry_sha256=plan['target_registry_sha256'],model_requests=0,production_changed=False)
  freeze(root/'matmul-g0-final.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
 except Exception as error:
  result=dict(status='matmul_g0_failed',device=device,error=type(error).__name__+': '+str(error),stage=str(work/'g0.stage.json'),model_requests=0,target_registry_sha256=plan['target_registry_sha256'],reason_class='controller_or_platform_or_compile_or_numeric')
  if (work/'g0.stage.json').exists():result['stage_record']=read(work/'g0.stage.json')
  freeze(root/'blocked-matmul-g0-final2.json',result);raise

if __name__=='__main__':
 cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())
