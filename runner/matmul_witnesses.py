"""Public, exactly representable MatMul probes; supplements unchanged v2 receipts."""
import argparse
import hashlib
import json
from pathlib import Path

VERSION='matmul-exact-witnesses-v1'
CASES=(
    {'id':'fp32-range-cancellation','shape':[127,255,129],'pattern':'range'},
    {'id':'fp32-small-increments','shape':[127,255,129],'pattern':'increments'},
    {'id':'fp32-small-increments-reversed','shape':[127,255,129],'pattern':'increments-reversed'},
    {'id':'last-k-only','shape':[127,255,129],'pattern':'tail'},
    {'id':'misaligned-contiguous','shape':[64,64,64],'pattern':'offset'},
)


def make_inputs(case,device='cpu'):
    import torch
    m,n,k=case['shape'];pattern=case['pattern']
    if pattern=='offset':
        # Both views are contiguous, but deliberately not naturally vector aligned.
        a=torch.empty(m*k+1,dtype=torch.float16,device=device)[1:].view(m,k)
        b=torch.empty(k*n+3,dtype=torch.float16,device=device)[3:].view(k,n)
        a.copy_(((torch.arange(m*k,device=device)%7)-3).reshape(m,k)*.25)
        b.copy_(((torch.arange(k*n,device=device)%5)-2).reshape(k,n)*.125)
        return a,b
    a=torch.zeros((m,k),dtype=torch.float16,device=device)
    b=torch.zeros((k,n),dtype=torch.float16,device=device)
    if pattern=='range':
        a.fill_(1024);b[:64].fill_(1);b[64:128].fill_(-1);b[128].fill_(.5)
    elif pattern in ('increments','increments-reversed'):
        a.fill_(1);a[:,0]=2048;a[:,-1]=-2048
        b.fill_(.25);b[0]=1;b[-1]=1
        if pattern.endswith('reversed'):a=a.flip(1).contiguous();b=b.flip(0).contiguous()
    elif pattern=='tail':a[:,-1]=.5;b[-1]=.5
    else:raise ValueError('unknown MatMul witness')
    return a,b


def validate(packages,roles,device_pci):
    import torch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph,prepare_launch
    from runner.weekly import check_call,check_lifecycle,tensor_hash
    from runner.task_registry import get_task_adapter
    from optimization.candidates import CandidateStore
    from optimization.prepared_source import validate_package
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    device=verify_assigned_device();assert device['pci_bus_id']==device_pci
    adapter=get_task_adapter('matmul_v1');task=adapter.task
    rows=[]
    with torch.inference_mode():
        for role,identity in [*roles.items(),('torch',None)]:
            package=None
            if identity is not None:
                item=packages[role];data=Path(item['path']).read_bytes()
                assert hashlib.sha256(data).hexdigest()==item['sha256']
                package=json.loads(data)
                candidate=CandidateStore().load(identity['candidate'],task_key='matmul_v1',
                                               task_hash=adapter.contract_descriptor()['task_hash'])
                validate_package(package,candidate.manifest_sha256)
            for case in CASES:
                values=make_inputs(case,'cuda');task.reference.validate_inputs(*values)
                input_hash=tensor_hash(*values)
                key='x'.join(map(str,case['shape']))
                if package is None:call=lambda *x:torch.mm(*x)
                else:
                    item=package['cases'][key]
                    launch=prepare_launch(LaunchGraph(item['graph'],item['io']))
                    def call(*inputs):
                        output=torch.full((case['shape'][0],case['shape'][1]),float('nan'),
                                          dtype=torch.float16,device=inputs[0].device)
                        launch(*inputs,output);return output
                checks=[check_call(task,call,values,atol=0.,rtol=0.) for _ in range(2)]
                life=check_lifecycle(task,call,values,atol=0.,rtol=0.)
                rows.append({'role':role,'case':case,'input_hash':input_hash,
                    'storage_offsets':[v.storage_offset() for v in values],
                    'address_mod_16':[v.data_ptr()%16 for v in values],
                    'checks':checks,'lifecycle':life,
                    'passed':all(c['status']=='provisional_pass' for c in checks) and life['status']=='provisional_pass'})
    return {'version':VERSION,'device':device,'cases':list(CASES),'rows':rows,
            'passed':bool(rows) and all(r['passed'] for r in rows),
            'exact_rationale':'dyadic operands and sums exactly representable in FP32; compare the final FP16 result exactly; independent of accumulation order',
            'contract':'supplementary public witnesses; original MatMul tolerance and historical validation profiles unchanged',
            'timing':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--packages',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();s=json.loads(a.spec.read_bytes())
    result=validate(json.loads(a.packages.read_bytes()),s['roles'],s['pci'])
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':result['passed'],'checks':len(result['rows']),'version':VERSION}))
