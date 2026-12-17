"""Monotonic nested spans. Exclusive task wall time is never a sum of nested spans."""
import functools
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class Ledger:
    def __init__(self,path):
        self.path=Path(path);self.stack=[];self.counter=0;self.context={}

    @contextmanager
    def span(self,kind,**facts):
        start=time.monotonic();wall=time.time();self.counter+=1;sid=self.counter
        parent=self.stack[-1] if self.stack else None;self.stack.append(sid)
        row=dict(id=sid,parent_span=parent,kind=kind,context=dict(self.context),facts=facts,
                 start_monotonic=start,start_unix=wall,status='passed')
        try:yield row
        except BaseException as e:
            row.update(status='failed',error=type(e).__name__+': '+str(e)[:300]);raise
        finally:
            row.update(end_monotonic=time.monotonic(),end_unix=time.time())
            row['seconds']=row['end_monotonic']-start;self.stack.pop()
            with self.path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')

    @contextmanager
    def instrument(self):
        """Process-local hooks around unchanged engine calls, including cold/hot compilation."""
        from agent import generation,generation_flow,generation_evidence,reduce_start,source_scoring
        from agent.advisor import Advisor
        from optimization import device_worker
        modules=(generation,generation_flow,generation_evidence,reduce_start,source_scoring,device_worker)
        original_compile=device_worker.compile_package;original_score=device_worker.score
        hooks=[]
        def wrap(fn,kind):
            @functools.wraps(fn)
            def call(*a,**kw):
                work=Path(a[0]);present=(work/'process.json').exists() if kind=='compile' else False
                cid=getattr(a[1],'id',None) if len(a)>1 else None
                with self.span(kind,work=str(work),candidate=cid,work_preexisting=present) as row:
                    value=fn(*a,**kw)
                    if kind=='compile':
                        row['facts']['cache_hit']=not (work/'process.json').exists()
                        row['facts']['package']=str(value)
                    return value
            return call
        compiled=wrap(original_compile,'compile');scored=wrap(original_score,'verify_and_timing')
        for mod in modules:
            for key,old,new in (('compile_package',original_compile,compiled),('score',original_score,scored)):
                if getattr(mod,key,None) is old:hooks.append((mod,key,old));setattr(mod,key,new)
        original_propose=Advisor.propose
        @functools.wraps(original_propose)
        def propose(advisor,payload,directory,seconds):
            with self.span('model_request',directory=str(directory),cached=(Path(directory)/'response.json').exists()):
                return original_propose(advisor,payload,directory,seconds)
        Advisor.propose=propose
        try:yield
        finally:
            Advisor.propose=original_propose
            for mod,key,old in reversed(hooks):setattr(mod,key,old)


def handoff_key(report,source_hash,manifest,package):
    """Fields that must match before evidence is shared between two target shapes."""
    keys=('task_hash','inputs','device','environment_id','environment_record','scoring_image',
          'timing_protocol_id','launch_binding','plan','shape_set_sha256','tolerance_record','precision_settings')
    return dict(source_hash=source_hash,manifest=manifest,package=package,
                bindings={k:report[k] for k in keys})
