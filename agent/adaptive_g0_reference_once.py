"""One authorized adaptive-03 LayerNorm L02 G0 reference and self-control only."""
import argparse
import json
import os
import time
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import freeze
from agent.source_scoring import bound,receipt
from runner.device import verify_assigned_device

if __package__:
    from . import adaptive_scope as scope,adaptive_development as engine
    from .cooperative_cost import Ledger
else:
    import adaptive_scope as scope,adaptive_development as engine
    from cooperative_cost import Ledger


def run(root,work_name='G0-final3'):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']))
    registry=plan['target_registry_json'];os.environ['HLK_ADAPTIVE_TARGETS']=registry
    if scope.registry_sha256()!=plan['target_registry_sha256']:raise ValueError('target registry hash mismatch')
    spec=next(x for x in plan['cases'] if x['task']=='layernorm_compat_v1' and x['shape']=='L02')
    device=verify_assigned_device()
    if device['pci_bus_id']!='0000:86:00.0':raise ValueError('G0 final retry must remain on 86:00.0')
    manifest=read(bound(spec['manifest']));engine.source_identity(spec,manifest)
    t,entry=engine.frozen(bound(plan['release']),'layernorm_compat_v1');t.target='L02';t.out=root/'layernorm_compat_v1';t.pci=device['pci_bus_id'];t.g0=spec['g0'];t.parent=t.store.load(t.g0)
    t.base=read(bound(manifest['baseline']));t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape'];t.state['spec']['baseline']=manifest['baseline'];t.state['candidates']={}
    work=t.out/work_name
    if work.exists():raise ValueError('G0-final exists; refusing retry')
    ledger=Ledger(root/'cost.jsonl');ledger.context=dict(task=t.task,shape=t.target)
    try:
        with scope.ScopedContainers(t.task,t.target),ledger.instrument():
            with ledger.span('adaptive03_G0_final_reference'):
                from agent.body_acceptance import start
                start(t,device,work)
            proof=t.state['candidates'][t.g0]['evaluation'];report=read(bound(proof));engine.check_scope(report,t.target)
            if report.get('status')!='provisional_pass':raise RuntimeError('G0 correctness/status '+str(report.get('status')))
            if report.get('source_candidate_id')!=t.g0 or report.get('device')!=device:raise RuntimeError('G0 identity/device mismatch')
            t.base=report;t.state['spec']['baseline']=proof
            pkg,graphs=engine.package(t,t.g0,report);t.state['candidates'][t.g0]=dict(evaluation=proof)
            controls=[engine.paired(t,work/f'control-{i}',f'control-{i}',t.g0,t.g0,ledger) for i in (1,2)]
        result=dict(status='provisional_pass',device=device,source_candidate_id=t.g0,source_hash=report['source_hash'],
                    task_hash=report['task_hash'],inputs=report['inputs'],timing_scope=report['timing_scope'],
                    evaluation=proof,report=report,controls=controls,graph=graphs['L02'],
                    target_registry_sha256=plan['target_registry_sha256'],formal_model_requests=0,production_changed=False)
        freeze(root/'g0-final.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
    except Exception as error:
        result=dict(status='g0_final_failed',device=device,error=type(error).__name__+': '+str(error),
                    stage=str(work/'g0.stage.json'),target_registry_sha256=plan['target_registry_sha256'],
                    model_requests=0,source_candidate_id=spec['g0'],reason_class='platform_or_compile_or_numeric_unknown_until_report')
        if (work/'g0.stage.json').exists():result['stage_record']=read(work/'g0.stage.json')
        freeze(root/'blocked-g0-final.json',result);raise


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--work-name',default='G0-final3');a=cli.parse_args();run(a.root.resolve(),a.work_name)
