"""Resume project E-series experiments without changing the production release."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path('/srv/shaowenjie-storage/hlk')
OUT = ROOT/'results/engineering/operator_skills/v6_evaluation01'
PRIVATE = ROOT.parent/'hlk-evaluation/v6_evaluation01'
FUSIONS = ('residual_rmsnorm_v1','matmul_bias_silu_v1')
BASIC = ('add_relu_fp16_v1','reduce_sum_v1','softmax_v1','rmsnorm_v1','matmul_v1')


def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value: raise ValueError('frozen record changed: '+str(path))
    else: save(path,value)


def register():
    from optimization.candidates import CandidateStore
    from optimization.candidate_spaces import configurations
    from optimization.fusion_search import materialize, profile_features
    from runner.task_registry import get_task_adapter
    s = read(OUT.parent/'validation01/selection.json')
    selected = {k:v['best'] for k,v in s['selection'].items() if k not in ('op01_f32_weekly_v2','op02_f32_weekly_v2')}
    for k in BASIC[:2]:
        selected[k] = next(j['roles']['best'] for j in s['jobs'] if j['task']==k)
    store = CandidateStore(); pools={}; parents={}
    shapes = {'residual_rmsnorm_v1':[[64,1536],[13,769]], 'matmul_bias_silu_v1':[[96,96,96],[31,263,133]]}
    for task in FUSIONS:
        adapter=get_task_adapter(task); source=ROOT/adapter.default_source
        parent=store.register(task,source.parent,source.name); parents[task]=parent.id
        items=[]
        for i,plan in enumerate(configurations(task)):
            c=materialize(store,task,parent,plan)
            vector,estimates=profile_features(task,plan,shapes[task],True)
            items.append({'index':i,'candidate':c.id,'manifest':c.manifest_sha256,'plan':plan,
                          'vector':vector,'prior':sum(vector),'estimates':estimates})
        pools[task]=items
    contracts={}
    for task,cid in selected.items():
        adapter=get_task_adapter(task); c=store.load(cid)
        contracts[task]={'candidate':cid,'manifest':c.manifest_sha256,
             'files':c.manifest['files'],'task_hash':adapter.contract_descriptor()['task_hash'],
             'contract':adapter.contract_descriptor(),
             'reference_sha256':sha(adapter.task.directory/'reference.py')}
    spec={'version':'bw1000-project-evaluation01','outer_sha256':sha(OUT/'evaluation-outer.json'),
          'pci':read(OUT/'device-selection.json')['pci'],'cpu':16,'selected':selected,'contracts':contracts,
          'parents':parents,'pools':pools,'development_shapes':shapes,
          'pool_policy':'original registered finite source spaces; equal warm device-package cache for all arms; genuine exhaustion retained',
          'methods':['random','grid','static','structural','calibrated'],
          'budgets':[16,32,64],'calibration_seeds':[81203],
          'primary_seeds':[81017,81029,81043],'repetitions':3,
          'ablation_seeds':[81017,81029,81043],
          'ablations':['full','without_lifecycle','without_calibration','fixed_fusion'],
          'timing':'runner.timing.benchmark_weekly_pair, normal allocation and full graph; no timer selection',
          'noise':{'floor':0.03,'max_relative_iqr':0.1,'controls':2,'confirm_processes':3,'stability_rechecks':1},
          'failure':'failed candidates consume an attempt; no partial-set score; platform failures max 2 attempts with separate receipts; stop on unhandled platform error',
          'costs':'shared compilation/preparation, per-candidate validation/timing/profile, and actual elapsed wall; model calls zero; no free duplicate/failure',
          'evaluation':'validation and final evaluator-owned splits frozen before development; final one submission after strategy/source/entry freeze',
          'mentor_signed':False,'production_changes':False,
          'source_files':{str(p.relative_to(ROOT)):sha(p) for p in [OUT/'experiment.py',OUT/'vault.py',OUT/'worker.py',ROOT/'optimization/prepared_source.py']},
          'prior_release':{'path':str(OUT.parent/'current-release.json'),'sha256':sha(OUT.parent/'current-release.json')}}
    freeze(OUT/'protocol.json',spec)
    print('REGISTERED',sha(OUT/'protocol.json'),len(pools[FUSIONS[0]]),len(pools[FUSIONS[1]]),flush=True)


@contextmanager
def admit(label):
    from optimization.jobs import device_slot
    from runner.device_pool import scan,choose
    selection=read(OUT/'device-selection.json'); pci=selection['pci']
    lock=ROOT/'results/source_optimization'/('.card-'+pci.replace(':','_')+'.lock')
    with device_slot(lock,wait_seconds=900) as slot:
        rows=scan(selection['mapping'])
        save(OUT/'admission'/(label+'-'+str(time.time_ns())+'.json'),rows)
        choose([r if r['pci_bus_id']==pci else {**r,'samples':[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
        yield slot


def container_job(name,operation,request,*,private=False,seconds=3600,profile=False):
    from optimization import device_worker as device
    from optimization.isolation import IMAGE
    from runner.process import run_command
    work=(PRIVATE if private else OUT)/'runs'/name
    work.mkdir(parents=True,exist_ok=True)
    request={**request,'operation':operation,'protocol_sha256':sha(OUT/'protocol.json')}
    freeze(work/'request.json',request)
    result=work/'published/result.json'
    if result.exists() and read(result).get('status')=='completed':return read(result)
    for attempt in (1,2):
        execution=work/('attempt-'+str(attempt))
        if (execution/'process.json').exists(): continue
        with admit(name) as slot:
            command,bind=device.container(execution,memory='8g')
            command.extend(['--cpuset-cpus','16','--env','PYTHONPATH='+str(ROOT)])
            for path in [OUT,ROOT/'agent',ROOT/'analysis',ROOT/'configs',ROOT/'tasks',ROOT/'results/source_candidates']:
                bind(path,path)
            if private:bind(PRIVATE,PRIVATE,readonly=False)
            published=work/'published';published.mkdir(exist_ok=True)
            bind(published,'/published',readonly=False)
            bind(work/'request.json','/request.json')
            try:
                if profile:
                    args=[*command,'--entrypoint','/usr/bin/bash',IMAGE,'-c',
                          device.BOOT.replace('exec python "$@"','exec /opt/dtk/bin/hipprof --hip-trace python "$@"'),
                          'worker',str(OUT/'worker.py'),'/request.json']
                    process=run_command(args,execution/'process.log',timeout=seconds,pass_fds=(slot,))
                    save(execution/'process.json',process)
                    # hipprof writes to the container cwd. Use a mapped workdir for its raw traces.
                else:device.run_container(execution,command,[str(OUT/'worker.py'),'/request.json'],seconds,slot)
            except Exception as error:
                save(execution/'failure.json',{'error':repr(error)});continue
        if result.exists() and read(result).get('status')=='completed':return read(result)
    raise RuntimeError('platform attempt budget exhausted: '+name)


def compile_one(task,cid,shapes,plan,folder):
    from optimization.prepared_source import build
    target=Path(folder)/'package-receipt.json'
    if target.exists():
        ref=read(target)
        if sha(ref['path'])!=ref['sha256']:raise ValueError('package bytes changed')
        return ref
    started=time.monotonic()
    try:
        with admit('compile-'+cid[:12]) as slot:
            package=build(task,cid,shapes,folder,threads=plan['threads'],block=plan['block'],slot=slot)
        ref={'path':str(package),'sha256':sha(package),'seconds':time.monotonic()-started,'status':'compiled'}
    except Exception as error:
        ref={'status':'compile_failed','error':repr(error),'seconds':time.monotonic()-started}
    save(target,ref);return ref


def smoke():
    spec=read(OUT/'protocol.json');task='rmsnorm_v1';cid=spec['selected'][task]
    ref=compile_one(task,cid,[[13,769]],{'threads':128,'block':256},OUT/'smoke/cold-rebuild')
    if ref['status']!='compiled':raise RuntimeError(str(ref))
    for rep in range(3):
        container_job('smoke-'+str(rep),'smoke',{'task':task,'candidate':cid,'package':ref,'shape':[13,769],'repeat':rep})


def prepare_pool():
    spec=read(OUT/'protocol.json');packages={}
    for task,items in spec['pools'].items():
        packages[task]={}
        for item in items:
            folder=OUT/'pool'/task/str(item['index'])
            packages[task][str(item['index'])]=compile_one(task,item['candidate'],spec['development_shapes'][task],item['plan'],folder)
            save(OUT/'pool-progress.json',packages)
            print('POOL',task,item['index'],packages[task][str(item['index'])]['status'],flush=True)
    freeze(OUT/'pool-packages.json',packages)


def calibrate():
    spec=read(OUT/'protocol.json')
    for task in FUSIONS:
        container_job('calibration-'+task,'search',{'task':task,'method':'calibrated','seed':81203,'maximum':3,'ablation':'full'})


def search_all():
    spec=read(OUT/'protocol.json')
    cells=[{'task':t,'method':m,'seed':s,'maximum':64,'ablation':'full'} for t in FUSIONS for m in spec['methods'] for s in spec['primary_seeds']]
    cells += [{'task':t,'method':'calibrated','seed':s,'maximum':32,'ablation':a} for t in FUSIONS for s in spec['ablation_seeds'] for a in spec['ablations'][1:]]
    random.Random(81001).shuffle(cells)
    freeze(OUT/'search-schedule.json',cells)
    for i,cell in enumerate(cells):
        name='-'.join(map(str,[cell['task'],cell['method'],cell['seed'],cell['ablation']]))
        container_job(name,'search',cell,seconds=7200)
        save(OUT/'search-progress.json',{'completed':i+1,'total':len(cells),'latest':name})
        print('SEARCH_COMPLETED',i+1,len(cells),name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['register','smoke','pool','calibrate','search'])
    args=parser.parse_args()
    if args.action=='register':return register()
    from runner.device_pool import binding_environment
    selected=read(OUT/'device-selection.json')['selected']
    os.environ.update({k:v for k,v in binding_environment(selected).items() if k in ('HIP_VISIBLE_DEVICES','HLK_DEVICE_INDEX','HLK_DEVICE_PCI')})
    {'smoke':smoke,'pool':prepare_pool,'calibrate':calibrate,'search':search_all}[args.action]()


if __name__=='__main__':main()
