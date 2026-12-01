"""At most two independent service capability probes, not operator generation trials."""
import json,time,urllib.request,urllib.error
from pathlib import Path
from runner.contract import ROOT
from runner.process import save
from runner.observation import digest
from agent.model_backends import get_backend,dispatch_before_deadline
from agent.python_module import python_bundle
P=ROOT/'results/engineering/p2/generation_channel10'
PREFIX='import torch\n'
INSTRUCTION='Final channel first bytes must be import torch followed by a newline; immediately continue the complete Python module.'
SYSTEM='Return only one complete Python source module, no discussion. End it with # END_GENERATED_MODULE. Reasoning stays in its separate channel.'
PAYLOAD={'task':'Nonoperator transport probe only: import torch as unused metadata and define build(n, *, block=256, threads=128) returning n+1. No kernel or target solution is requested.'}
class Transport:
 def dispatch(self,config,body,seconds):
  request=urllib.request.Request(config['base_url'].rstrip('/')+'/chat/completions',data=body,headers={'Content-Type':'application/json'})
  try:
   with urllib.request.urlopen(request,timeout=seconds) as response:return {'http_status':response.status,'body':response.read(2**21).decode()}
  except urllib.error.HTTPError as error:return {'http_status':error.code,'body':error.read(2**20).decode(errors='replace')}
def probe(mode):
 work=P/'probes'/mode;work.mkdir(parents=True,exist_ok=True)
 if (work/'result.json').exists():return json.loads((work/'result.json').read_bytes())
 if (work/'request.json').exists():raise RuntimeError('unknown existing probe reservation, no redispatch')
 config=json.loads((ROOT/'configs/source_generation.json').read_bytes())['model'];config['base_url']='http://127.0.0.1:8003/v1';config['seed']=601
 system=SYSTEM+(' '+INSTRUCTION if mode=='instruction' else '')
 body=get_backend(config).request(config,system,PAYLOAD,None)
 if mode=='guided':body['structured_outputs']={'regex':PREFIX+r'[\s\S]*'}
 save(work/'request.json',body);started=time.time();save(work/'request-state.json',{'status':'dispatched','started':started,'request_sha256':digest(work/'request.json'),'model_request_index':'probe','reasoning_expected':True})
 result={'mode':mode,'actual_requests':1,'protocol_source_prefix_bytes':13 if mode in ('guided','instruction') else 0,'externally_inserted_source_bytes':0}
 try:
  reply=dispatch_before_deadline(Transport(),config,json.dumps(body).encode(),900);save(work/'http-response.json',reply)
  if reply['http_status']!=200:
   result.update(status='known_http_rejection',http_status=reply['http_status'],admitted=False)
  else:
   raw=json.loads(reply['body']);save(work/'response.json',raw);choice=raw['choices'][0];message=choice.get('message') or {};text=message.get('content') or '';usage=raw.get('usage') or {};reasoning=message.get('reasoning') or message.get('reasoning_content') or ''
   module=False
   try:python_bundle(text);module=text.strip().endswith('# END_GENERATED_MODULE')
   except (ValueError,SyntaxError):pass
   thought=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0)
   result.update(status='response_received',finish_reason=choice.get('finish_reason'),usage=usage,content_chars=len(text),reasoning_chars=len(reasoning),reasoning_tokens=thought,prefix_matched=text.startswith(PREFIX),strict_module=module,response_model=raw.get('model'))
   result['admitted']=choice.get('finish_reason')=='stop' and module and text.startswith(PREFIX) and thought>0 and len(reasoning)>0 and raw.get('model')==config['name']
 except Exception as error:result.update(status='result_unknown',error=type(error).__name__+': '+str(error)[:400],admitted=False)
 result['seconds']=time.time()-started;save(work/'result.json',result);save(work/'request-state.json',{'status':result['status'],'seconds':result['seconds'],'request_sha256':digest(work/'request.json')});print(json.dumps(result),flush=True);return result
if __name__=='__main__':
 first=probe('guided');second=probe('baseline' if first['admitted'] else 'instruction')
 chosen='guided_regex_v1' if first['admitted'] else 'start_instruction_v1' if second['admitted'] else None
 save(P/'mechanism-selection.json',{'first':first,'second':second,'selected':chosen,'model_probe_requests':2,'gates':'reasoning evidence + strictstop/module + model-emitted prefix, no injectedsource','no_operator_success_claim':True,'latency':'tiny paired probes, not causal overhead estimator'})
 print('SELECTED',chosen,flush=True)
