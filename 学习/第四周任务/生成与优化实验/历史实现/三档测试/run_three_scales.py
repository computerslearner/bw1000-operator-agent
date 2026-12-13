"""Sequential generation and tool-calling optimization for both learning tasks."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from agent.generation import prepare
from runner.contract import ROOT
from runner.process import save

BATCH=ROOT/'learning/three-scales'
WRAPPER=ROOT/'learning/three-scales-on-card.sh'


def read(path):return json.loads(Path(path).read_bytes())


def stage(label,arguments):
    started=time.time()
    print(label,flush=True)
    with (BATCH/(label+'.log')).open('a') as log:
        result=subprocess.run(['bash',str(WRAPPER),sys.executable,*arguments],stdout=log,stderr=subprocess.STDOUT)
    save(BATCH/(label+'-stage.json'),{'arguments':arguments,'returncode':result.returncode,
                                     'started_at':started,'ended_at':time.time()})
    return result.returncode


def main():
    with (BATCH/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(BATCH/'batch-state.json') if (BATCH/'batch-state.json').exists() else {'status':'running','tasks':{}}
        save(BATCH/'batch-state.json',state)
        smoke=BATCH/'smoke-passed.json'
        if not smoke.exists():
            if stage('smoke',['-u',str(ROOT/'learning/smoke_linkage.py')]):
                raise RuntimeError('Integration smoke failed; inspect the recorded log before model dispatch')
            save(smoke,{'passed':True,'new_model_requests':0})
        for task in ['reduce_sum_v1','softmax_v1']:
            if state['tasks'].get(task,{}).get('status')=='completed':continue
            marker=BATCH/f'generation-{task}.json'
            if not marker.exists():
                prepared=prepare(task);save(marker,{'id':prepared['id']})
            rid=read(marker)['id']
            phase=state['tasks'].setdefault(task,{'generation_id':rid})
            phase['status']='generation';save(BATCH/'batch-state.json',state)
            deadline=time.monotonic()+3600
            while True:
                rc=stage('generation-'+task,['-u','-m','agent.generation','verified-run',rid,'--budget','3'])
                generated=read(ROOT/'results/source_generation'/rid/'generation.json')
                if rc!=75 or time.monotonic()>=deadline:break
                # Deferred admission did not dispatch; resume the same trial and budget.
                time.sleep(15)
            if rc:
                phase.update(status='generation_stopped',generation_status=generated['status'],model_calls=generated['model_calls'])
                save(BATCH/'batch-state.json',state)
                continue
            if stage('delivery-'+task,['-u','-m','agent.generation','deliver',rid]):
                phase['status']='delivery_stopped';save(BATCH/'batch-state.json',state);continue
            phase['status']='optimization';save(BATCH/'batch-state.json',state)
            arguments=['-u',str(ROOT/'learning/pilot.py'),task,rid]
            if (BATCH/'optimization'/task/'experiment.json').exists():arguments+=['--recover']
            rc=stage('optimization-'+task,arguments)
            phase['status']='completed' if rc==0 else 'optimization_stopped'
            save(BATCH/'batch-state.json',state)
        state['status']='completed' if all(r['status']=='completed' for r in state['tasks'].values()) else 'completed_with_missing'
        save(BATCH/'batch-state.json',state)


if __name__=='__main__':main()
