"""Trusted target-only scoring bootstrap and process-local container binding."""
import ast
import base64
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

TARGETS={'matmul_v1':('L01',(512,512,512)),
         'layernorm_compat_v1':('L03',(4096,1024)),
         'reduce_sum_v1':('M03',(1024,256))}


def registry_payload():
    registry_file=Path('/adaptive-registry.json')
    if registry_file.exists():return registry_file.read_text(), 'file:/adaptive-registry.json'
    value=os.environ.get('HLK_ADAPTIVE_TARGETS')
    if value:return value, 'env:HLK_ADAPTIVE_TARGETS'
    encoded=os.environ.get('HLK_ADAPTIVE_TARGETS_B64')
    if encoded:return base64.b64decode(encoded.encode()).decode(), 'env:HLK_ADAPTIVE_TARGETS_B64'
    if not value and os.environ.get('HLK_ADAPTIVE_TARGET_DIMS'):
        dims=tuple(int(x) for x in os.environ['HLK_ADAPTIVE_TARGET_DIMS'].split(','))
        return json.dumps({os.environ['HLK_ADAPTIVE_TASK']:[os.environ['HLK_ADAPTIVE_SHAPE'],list(dims)]},separators=(',',':')), 'env:derived_dims'
    return '', 'default'


def registered_targets():
    value,_=registry_payload()
    if not value:return TARGETS
    extra=json.loads(value);result=dict(TARGETS)
    for task,item in extra.items():result[task]=(item[0],tuple(item[1]))
    return result


def canonical_registry_json(value=None):
    """Stable merged registry used by plan, host and container hashes."""
    if value is None:
        value,_=registry_payload()
    extra=json.loads(value) if value else {}
    merged=dict(TARGETS)
    for task,item in extra.items():merged[task]=(item[0],tuple(item[1]))
    return json.dumps({k:[v[0],list(v[1])] for k,v in sorted(merged.items())},sort_keys=True,separators=(',',':'))


def registry_json():
    return canonical_registry_json()


def registry_sha256():
    return hashlib.sha256(registry_json().encode()).hexdigest()


def registry_diagnostic(task,shape):
    targets=registered_targets();dims=list(targets[task][1]) if task in targets else None
    return dict(task=task,shape=shape,registry_source=registry_payload()[1],registry_sha256=registry_sha256(),
                keys=sorted(targets),target_shape=targets.get(task,(None,None))[0],target_dims=dims)


def require(task,shape):
    if task not in registered_targets() or registered_targets()[task][0]!=shape:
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
        scope_task,scope_shape=self.task,self.shape;bootstrap=Path(__file__).resolve()
        def run(work,command,arguments,seconds,slot):
            if list(arguments)==['--adaptive-diagnostic']:
                diag_task=os.environ['HLK_ADAPTIVE_DIAG_TASK'];diag_shape=os.environ['HLK_ADAPTIVE_DIAG_SHAPE']
                command=[*command,'--mount',f'type=bind,src={bootstrap},dst=/adaptive.py,readonly']
                command += ['--env','HLK_ADAPTIVE_DIAG_TASK='+diag_task,'--env','HLK_ADAPTIVE_DIAG_SHAPE='+diag_shape]
                registry=canonical_registry_json(os.environ.get('HLK_ADAPTIVE_TARGETS'))
                registry_file=Path(work/'adaptive-registry.json');registry_file.write_text(registry+'\n')
                command += ['--mount',f'type=bind,src={registry_file},dst=/adaptive-registry.json,readonly']
                Path(work/'adaptive-scope-command.json').write_text(json.dumps(command,ensure_ascii=False)+'\n')
                return self.original(work,command,arguments,seconds,slot)
            if list(arguments[:2])==['-m','runner.evaluate']:
                if '--task' not in arguments or arguments[arguments.index('--task')+1]!=scope_task:
                    raise ValueError('scoring task differs from scoped task')
                command=[*command,'--mount',f'type=bind,src={bootstrap},dst=/adaptive.py,readonly',
                         '--env','HLK_ADAPTIVE_TASK='+scope_task,'--env','HLK_ADAPTIVE_SHAPE='+scope_shape]
                registry=os.environ.get('HLK_ADAPTIVE_TARGETS')
                if registry:
                    encoded=base64.b64encode(registry.encode()).decode()
                    canonical=canonical_registry_json(registry)
                    save_env={'task':scope_task,'shape':scope_shape,'registry_sha256':hashlib.sha256(canonical.encode()).hexdigest(),
                              'registry_length':len(registry),'encoded_length':len(encoded)}
                    Path(work/'adaptive-scope-env.json').write_text(json.dumps(save_env,sort_keys=True)+'\n')
                    command += ['--env','HLK_ADAPTIVE_TARGETS='+registry]
                    command += ['--env','HLK_ADAPTIVE_TARGETS_B64='+encoded]
                    targets=json.loads(registry)
                    dims=targets[scope_task][1]
                    command += ['--env','HLK_ADAPTIVE_TARGET_DIMS='+','.join(str(x) for x in dims)]
                    command += ['--env','HLK_ADAPTIVE_TARGETS_SHA256='+hashlib.sha256(canonical.encode()).hexdigest()]
                    Path(work/'adaptive-scope-command.json').write_text(json.dumps(command,ensure_ascii=False)+'\n')
                    registry_file=Path(work/'adaptive-registry.json')
                    registry_file.write_text(canonical+'\n')
                    command += ['--mount',f'type=bind,src={registry_file},dst=/adaptive-registry.json,readonly']
                arguments=['/adaptive.py','--evaluate',*arguments[2:]]
            elif list(arguments[:2])==['-m','runner.compare']:
                if '--shape-id' not in arguments or arguments[arguments.index('--shape-id')+1]!=scope_shape:
                    raise ValueError('paired timing outside authorized target')
            elif list(arguments[:2])==['-m','runner.profile']:
                raise ValueError('no additional profiling authorized in this small development run')
            return self.original(work,command,arguments,seconds,slot)
        device_worker.run_container=run
        return self
    def __exit__(self,*args):self.module.run_container=self.original


def bootstrap():
    sys.path.insert(0,str(Path.cwd()))
    if sys.argv[1]=='--diagnostic':
        task=os.environ['HLK_ADAPTIVE_DIAG_TASK'];shape=os.environ['HLK_ADAPTIVE_DIAG_SHAPE']
        data=registry_diagnostic(task,shape)
        require(task,shape);data['accept_target']=True
        rejects={}
        for old_task,old_shape in [('layernorm_compat_v1','L03'),('reduce_sum_v1','M03')]:
            try:require(old_task,old_shape)
            except ValueError:rejects[f'{old_task}:{old_shape}']=True
            else:rejects[f'{old_task}:{old_shape}']=False
        data['reject_legacy']=rejects;print(json.dumps(data,ensure_ascii=False,sort_keys=True),flush=True);return 0
    if sys.argv[1]=='--evaluate':
        import runner.evaluate as evaluate
        from runner.process import save
        task=os.environ['HLK_ADAPTIVE_TASK'];shape=os.environ['HLK_ADAPTIVE_SHAPE'];require(task,shape)
        print(json.dumps({'adaptive_registry':registry_diagnostic(task,shape)},sort_keys=True),flush=True)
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
        expected=os.environ.get('HLK_ADAPTIVE_TARGETS_SHA256')
        if expected and expected!=registry_sha256():raise ValueError('adaptive target registry hash mismatch in container')
        print(json.dumps({'adaptive_registry':registry_diagnostic(request['task_key'],request['timing_shape_id'])},sort_keys=True),flush=True)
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
             bootstrap_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             target_registry_sha256=registry_sha256())
        save(result,data);return status
    raise ValueError('unsupported bootstrap action')


if __name__=='__main__':sys.exit(bootstrap())
