"""Trusted target-only scoring bootstrap and process-local container binding."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

TARGETS={'matmul_v1':('L01',(512,512,512)),
         'layernorm_compat_v1':('L03',(4096,1024)),
         'reduce_sum_v1':('M03',(1024,256))}


def require(task,shape):
    if task not in TARGETS or TARGETS[task][0]!=shape:
        raise ValueError('outside the three authorized development points')


def selected_worker(function_source):
    tree=ast.parse(function_source);hits=0
    class Select(ast.NodeTransformer):
        def visit_For(self,node):
            nonlocal hits
            if (isinstance(node.target,ast.Name) and node.target.id=='row'
                    and any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                            and n.func.id=='benchmark_weekly_pair' for n in ast.walk(node))):
                hits+=1
                guard=ast.parse('if row["shape_id"] != request["timing_shape_id"]:\n    continue').body[0]
                node.body.insert(0,guard)
            return self.generic_visit(node)
    tree=Select().visit(tree)
    if hits!=1:raise ValueError('trusted timing loop differs from audited implementation')
    return ast.fix_missing_locations(tree)


class ScopedContainers:
    def __init__(self,task,shape):require(task,shape);self.task=task;self.shape=shape
    def __enter__(self):
        from optimization import device_worker
        self.module=device_worker;self.original=device_worker.run_container
        task,shape=self.task,self.shape;bootstrap=Path(__file__).resolve()
        def run(work,command,arguments,seconds,slot):
            if list(arguments[:2])==['-m','runner.evaluate']:
                if '--task' not in arguments or arguments[arguments.index('--task')+1]!=task:
                    raise ValueError('scoring task differs from scoped task')
                command=[*command,'--mount',f'type=bind,src={bootstrap},dst=/adaptive.py,readonly',
                         '--env','HLK_ADAPTIVE_TASK='+task,'--env','HLK_ADAPTIVE_SHAPE='+shape]
                arguments=['/adaptive.py','--evaluate',*arguments[2:]]
            elif list(arguments[:2])==['-m','runner.compare']:
                if '--shape-id' not in arguments or arguments[arguments.index('--shape-id')+1]!=shape:
                    raise ValueError('paired timing outside authorized target')
            elif list(arguments[:2])==['-m','runner.profile']:
                raise ValueError('no additional profiling authorized in this small development run')
            return self.original(work,command,arguments,seconds,slot)
        device_worker.run_container=run
        return self
    def __exit__(self,*args):self.module.run_container=self.original


def bootstrap():
    sys.path.insert(0,str(Path.cwd()))
    if sys.argv[1]=='--evaluate':
        import runner.evaluate as evaluate
        from runner.process import save
        task=os.environ['HLK_ADAPTIVE_TASK'];shape=os.environ['HLK_ADAPTIVE_SHAPE'];require(task,shape)
        original=evaluate.run_command
        def child(command,*args,**kwargs):
            if list(command[1:3])!=['-m','runner.worker']:raise ValueError('unexpected scorer child')
            file=Path(command[3]);request=json.loads(file.read_bytes())
            if request['task_key']!=task:raise ValueError('worker task mismatch')
            request['timing_shape_id']=shape;save(file,request)
            return original([command[0],'/adaptive.py','--worker',str(file)],*args,**kwargs)
        evaluate.run_command=child
        sys.argv=[evaluate.__file__,*sys.argv[2:]]
        return evaluate.main()
    if sys.argv[1]=='--worker':
        from runner import weekly,worker
        from runner.process import save
        file=Path(sys.argv[2]);request=json.loads(file.read_bytes())
        require(request['task_key'],request['timing_shape_id'])
        text=inspect.getsource(weekly.run_request)
        code=selected_worker(text)
        exec(compile(code,weekly.__file__+'[adaptive-target-only]','exec'),weekly.__dict__)
        status=worker.run(file)
        result=file.with_name('worker_result.json');data=json.loads(result.read_bytes())
        measured={r['shape_id'] for r in data.get('timing',{}).get('shapes',[])}
        if measured-set([request['timing_shape_id']]):raise ValueError('out-of-scope timing observed')
        data['timing_scope']=dict(authorized_shape=request['timing_shape_id'],measured=sorted(measured),
             correctness_scope='unchanged full contract',trusted_worker_sha256=hashlib.sha256(text.encode()).hexdigest(),
             bootstrap_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        save(result,data);return status
    raise ValueError('unsupported bootstrap action')


if __name__=='__main__':sys.exit(bootstrap())
