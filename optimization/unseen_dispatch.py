"""Frozen P6 selectors. Input is the pre-existing 7B development table only."""
import math
from optimization.runtime_dispatch import distance

POLICIES=('fixed_late','fixed_half','nearest','weighted3','nearest_domain','engineering','original')

def ranking(table,shape):
 return sorted([{'shape':r['shape'],'distance':distance(shape,r['shape']),'index':i} for i,r in enumerate(table['rows'])],key=lambda x:(x['distance'],x['index']))

def choose(table,shape,policy):
 if policy=='fixed_late':return 'late256'
 if policy=='fixed_half':return 'half_output'
 if policy=='original':
  from kernels.hcu.projection_dispatch_fp16 import route
  return 'half_output' if route(*shape)=='half_output' else 'late256'
 if policy=='engineering':return 'half_output' if shape[0]==1 else 'late256'
 ranked=ranking(table,shape)
 if policy=='nearest_domain':
  row=table['rows'][ranked[0]['index']]
  return min((r for r in table['candidates'] if row['valid'][r]),key=lambda c:(row['us'][c],c))
 eligible=[c for c in table['candidates'] if all(row['valid'][c] for row in table['rows'])]
 def score(candidate):
  if policy=='nearest':return table['rows'][ranked[0]['index']]['us'][candidate]
  if policy=='weighted3':
   neighbors=ranked[:3];weights=[1/max(1e-6,r['distance']) for r in neighbors]
   return math.exp(sum(w*math.log(table['rows'][r['index']]['us'][candidate]) for w,r in zip(weights,neighbors))/sum(weights))
  raise ValueError('unknown dispatch policy')
 return min(eligible,key=lambda c:(score(c),c))

class FrozenDispatch:
 """Same warm lookup boundary for every policy; no evaluation labels are accepted."""
 def __init__(self,table,policy,functions,shape):
  self.table=table;self.policy=policy;self.functions=functions;self.shape=tuple(shape);self.cache={};self.fallbacks=[]
 def __call__(self,a,b,bias):
  shape=(a.shape[0],b.shape[1],a.shape[1])
  if shape!=self.shape:raise ValueError('shape differs from frozen compiled specialization')
  if shape not in self.cache:self.cache[shape]=choose(self.table,shape,self.policy)
  candidate=self.cache[shape]
  try:return self.functions[candidate](a,b,bias)
  except (RuntimeError,ValueError) as error:
   # A runtime exception is observable in deployment. Numerical test labels are not.
   self.fallbacks.append({'candidate':candidate,'error':type(error).__name__+': '+str(error)})
   return self.functions['late256'](a,b,bias)
