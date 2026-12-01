"""Explicit optional planning stage with the same durable total-call ledger."""
import time
from pathlib import Path
from agent.advisor import Advisor
from agent.source_rounds import reported_usage
from runner.process import save
from runner.observation import digest

SYSTEM="""根据给定任务合同给出短实现计划，最终通道只输出不超过1800字符的要点。只规划数据类型、归约/累加、尾部、输出所有权和验证；不要生成源码、函数体、代码围栏或命令。思考保持独立reasoning通道，不在最终通道重复推敲。计划是待验证建议，不改变数值合同。"""
class PlanningAdvisor(Advisor):
 def parse_response(self,raw,request_bytes):
  text,usage=self.decode_response(raw,request_bytes)
  if len(text)>1800 or '```' in text or 'def build' in text or 'import tilelang' in text:raise ValueError('planning response must be short prose, not source or continued reasoning')
  return text,usage

def ensure_plan(folder,state,prompt):
 from agent.generation_flow import bound,read
 config=read(bound(state['config']))['model']
 if config.get('generation_strategy','direct')=='direct' or state.get('origin')!='model':return state
 if config.get('generation_strategy')!='plan_then_source':raise ValueError('unknown generation strategy')
 if state.get('planning'):
  bound(state['planning']);return state
 if state['status'] not in ('awaiting_model','running') or state.get('model_calls',0)>1:return state
 work=folder/'planning';work.mkdir(exist_ok=True)
 if state['status']=='awaiting_model':
  save(work/'prompt.json',prompt)
  state.setdefault('attempts',[]).append({'index':1,'kind':'plan','directory':str(work),'prompt_sha256':digest(work/'prompt.json'),'status':'running','started':time.time()})
  state.update(model_calls=1,status='running',stage='planning',attempt_directory=str(work));save(folder/'generation.json',state)
 if state['stage']!='planning':return state
 current=state['attempts'][0]
 if digest(work/'prompt.json')!=current['prompt_sha256']:raise ValueError('planning prompt changed')
 advisor=PlanningAdvisor(config,system=SYSTEM)
 try:
  text,usage=advisor.propose(read(work/'prompt.json'),work,config['timeout_seconds'])
  save(work/'plan.json',{'text':text,'kind':'model_plan_not_code','usage':usage})
  state.update(status='awaiting_model',stage='prepare',planning={'path':str(work/'plan.json'),'sha256':digest(work/'plan.json')})
  current.update(status='plan_pass',stage='planning')
 except Exception as error:
  unknown=(work/'request.json').exists() and not (work/'response.json').exists()
  state.update(status='model_result_unknown' if unknown else 'planning_failed',stage='planning',error=type(error).__name__+': '+str(error)[:1000])
  current.update(status=state['status'],stage='planning',error=state['error'])
 finally:
  current.update(seconds=max(0,time.time()-current['started']),usage=reported_usage(work/'response.json') if (work/'response.json').exists() else {})
  for filename,field in (('request.json','request_sha256'),('response.json','response_sha256')):
   if (work/filename).exists():current[field]=digest(work/filename)
  save(folder/'generation.json',state)
 return state
