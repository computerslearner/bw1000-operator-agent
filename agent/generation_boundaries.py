"""Deterministic visible precision boundaries, additional to private uniform inputs."""
PROFILES=('uniform_v1','contract_boundaries_v2')

def specs(task,profile):
 if profile not in PROFILES:raise ValueError('unknown validation profile')
 if profile=='uniform_v1' or task!='layernorm_compat_v1':return []
 return [{'case_id':'centered-near-constant-'+str(i),'shape':[32,8192],'base':base,'tail_delta':-0.03125,'gamma':1.,'beta':0.} for i,base in enumerate([0.99951171875,0.93798828125,0.75048828125])]

def complete(rows,task,profile):
 expected=specs(task,profile)
 try:
  actual=[r['input'] for r in rows]
  if len(actual)!=len(expected) or len({r['case_id'] for r in actual})!=len(actual) or {r['case_id'] for r in actual}!={r['case_id'] for r in expected}:return False
  return all(r['input'] in expected and len(r['checks'])==2 and all(c['status']=='provisional_pass' for c in r['checks']) and r['lifecycle']['status']=='provisional_pass' for r in rows)
 except (KeyError,TypeError):return False

def first_failure(rows):
 for row in rows:
  bad=next((c for c in row['checks'] if c['status']!='provisional_pass'),None)
  if bad or row['lifecycle']['status']!='provisional_pass':return {'kind':'visible_precision_boundary','input':row['input'],'first_violation':(bad or {}).get('first_violation'),'check':bad,'lifecycle':row['lifecycle'],'candidate_intermediates':'unknown','reference_definition':'original FP32 centered population variance, epsilon/tolerance unchanged'}
 return None

def run(data,task,task_key,profile):
 import torch
 from runner.device_package import LaunchGraph
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 rows=[]
 for spec in specs(task_key,profile):
  item=next((v for v in data['cases'].values() if v['shape']==spec['shape']),None)
  if item is None:raise ValueError('required boundary geometry missing from bound device package')
  graph=LaunchGraph(item['graph'],item['io']);cpu=(torch.full(spec['shape'],spec['base'],dtype=torch.float16),torch.full((spec['shape'][1],),spec['gamma'],dtype=torch.float16),torch.full((spec['shape'][1],),spec['beta'],dtype=torch.float16));cpu[0][:,-1]=spec['base']+spec['tail_delta'];values=tuple(v.to('cuda') for v in cpu);counter={'calls':0,'device_launches':0}
  def call(*inputs):
   output=torch.full(task.output_shape(inputs),float('nan'),dtype=getattr(torch,task.output_dtype),device=inputs[0].device);graph(*inputs,output);counter['calls']+=1;counter['device_launches']+=len(item['graph']['calls']);return output
  checks=[check_call(task,call,values,atol=task.atol,rtol=task.rtol) for _ in range(2)];life=check_lifecycle(task,call,values,atol=task.atol,rtol=task.rtol);rows.append({'input':spec,'input_sha256':tensor_hash(*cpu),'checks':checks,'lifecycle':life,'runtime_cumulative':dict(counter)})
 return rows
