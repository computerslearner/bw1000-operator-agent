"""Explicit logical forks of one physical first response, never a fresh model sample."""
import copy,json
from pathlib import Path
from agent import generation
from agent.generation_flow import bound
from runner.contract import report_run_id
from runner.observation import digest
from runner.process import save

def fork(first_id,config_path,run_id=None):
 source=generation.RUNS/report_run_id(first_id);original=source/'generation.json';state=json.loads(original.read_bytes())
 if state['origin']!='model' or state['model_calls']!=1 or state['status'] in ('running','awaiting_model'):raise ValueError('fork requires one completed physical first attempt')
 config_path=Path(config_path).resolve();config=json.loads(config_path.read_bytes())['model'];old=json.loads(bound(state['config']).read_bytes())['model']
 if {k:v for k,v in old.items() if k!='generation_repair'}!={k:v for k,v in config.items() if k!='generation_repair'}:raise ValueError('shared first branches may change only repair strategy')
 prepared=json.loads((source/'prepared_request.json').read_bytes());prompt=json.loads((source/'prompt.json').read_bytes())
 if generation.generation_advisor(config).request_data(prompt)!=prepared:raise ValueError('fork initial model request differs')
 target=generation.RUNS/report_run_id(run_id);target.mkdir(parents=True,exist_ok=False)
 for name in ('prepared_request.json','prompt.json'):(target/name).write_bytes((source/name).read_bytes())
 (target/'shared-first-state.json').write_bytes(original.read_bytes());result=copy.deepcopy(state);result.update(id=target.name,config={'path':str(config_path),'sha256':digest(config_path)})
 first=state['attempts'][0];result['shared_first']={'run_id':first_id,'state_snapshot':{'path':str(target/'shared-first-state.json'),'sha256':digest(target/'shared-first-state.json')},'request_sha256':first.get('request_sha256'),'response_sha256':first.get('response_sha256'),'logical_inherited_calls':1,'new_physical_calls':0}
 save(target/'generation.json',result);return result
