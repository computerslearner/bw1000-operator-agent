"""Local stdio MCP transport. Every execution delegates to the bounded CLI engine."""
import argparse
import json
import sys
from pathlib import Path

from agent.search import launch_search
from runner.contract import ROOT


class ToolServer:
    def __init__(self,config_path):
        self.config_path=str(config_path)
        self.execution_used=False

    def handle(self,request):
        method=request['method']
        if method=='initialize':
            return {'protocolVersion':'2024-11-05','capabilities':{'tools':{}},
                    'serverInfo':{'name':'hlk-agent','version':'0.1.0'}}
        if method=='ping': return {}
        if method=='tools/list':
            return {'tools':[
                {'name':'describe_task','description':'Read the registered task, candidates and budgets; no GPU or model work.',
                 'inputSchema':{'type':'object','properties':{},'additionalProperties':False}},
                {'name':'source_session','description':'Read a source proposal, validation status, and operation receipts.',
                 'inputSchema':{'type':'object','properties':{'session_id':{'type':'string'}},
                                'required':['session_id'],'additionalProperties':False}},
                {'name':'source_campaign','description':'Start, inspect or resume a bounded source optimization campaign.',
                 'inputSchema':{'type':'object','properties':{'operation':{'enum':['start','show','resume']},
                    'id':{'type':'string'},'baseline':{'type':'string'},'profile':{'type':'string'},'comparison_profile':{'type':'string'},
                    'session':{'type':'string'},'mode':{'enum':['F0','F1','F2','F3']},'limits':{'type':'object'},
                    'history_record':{'type':'string'},'history_feedback':{'type':'boolean'},'library_feedback':{'type':'boolean'},
                    'focus':{'type':'string'},'target_shape':{'type':'string'},'review':{'type':'boolean'},'operator_skill':{'type':'boolean'},
                    'repair_feedback':{'enum':[False,True,'v2']},'repair_first':{'type':'boolean'},
                    'hardware_snapshot':{'type':'string'}},
                    'required':['operation','id'],'additionalProperties':False}},
                {'name':'run_search','description':'Run one bounded reviewed-candidate search using the same CLI evaluator. One execution per server session.',
                 'inputSchema':{'type':'object','properties':{'policy':{'enum':['fixed','live']},
                    'feedback':{'enum':['F0','F1','F2','F3']}},'additionalProperties':False}}]}
        if method!='tools/call': raise LookupError('unknown method')
        params=request['params'];name=params['name'];arguments=params.get('arguments',{})
        if not isinstance(arguments,dict): raise ValueError('arguments must be an object')
        if name=='describe_task':
            if arguments: raise ValueError('describe_task takes no arguments')
            path=(ROOT/self.config_path).resolve()
            if not path.is_relative_to(ROOT/'configs'): raise ValueError('config outside project configs')
            value=json.loads(path.read_text())
        elif name=='source_session':
            if set(arguments) != {'session_id'} or not isinstance(arguments['session_id'], str):
                raise ValueError('source_session requires one session_id')
            from agent.source_workflow import open_session
            directory, value = open_session(arguments['session_id'])
            for filename in ('evaluation.stage.json', 'comparison.stage.json', 'validation.json'):
                path = directory / filename
                if path.is_file():
                    value[filename[:-5]] = json.loads(path.read_bytes())
        elif name=='source_campaign':
            from agent.source_campaign import start, resume, location, record, summary
            options = arguments.copy()
            operation = options.pop("operation",None)
            task_id = options.pop("id",None)
            folder = location(task_id)
            if operation == "start" and not set(options)-{"baseline","profile","comparison_profile","session","mode","limits","focus","review","operator_skill","repair_feedback","repair_first","target_shape","history_record","history_feedback","library_feedback","hardware_snapshot"}:
                start(task_id,**options)
                value = summary(resume(task_id))
            elif operation == "show" and not options:
                value = summary(record(folder/"campaign.json"))
            elif operation == "resume" and not options:
                value = summary(resume(task_id))
            else:
                raise ValueError("invalid source campaign operation or arguments")
        elif name=='run_search':
            if (set(arguments)-{'policy','feedback'} or arguments.get('policy','fixed') not in ('fixed','live')
                    or arguments.get('feedback','F3') not in ('F0','F1','F2','F3')):
                raise ValueError('unknown arguments, policy or feedback')
            if self.execution_used:
                return {'isError':True,'content':[{'type':'text','text':'Session execution budget exhausted; inspect the saved trajectory.'}]}
            self.execution_used=True
            state,directory=launch_search(self.config_path,policy=arguments.get('policy','fixed'),mode=arguments.get('feedback','F3'))
            value={'status':state['status'],'outcome':state['outcome'],'best_valid':state['best_valid'],
                   'trajectory':str(directory/'trajectory.json')}
        else: raise ValueError('unknown tool')
        return {'isError':name=='run_search' and value['status']=='failed',
                'content':[{'type':'text','text':json.dumps(value,ensure_ascii=False)}]}


def serve(server,source,sink):
    for line in source:
        message=None
        try:
            if len(line)>1024*1024: raise ValueError('request exceeds 1 MiB')
            message=json.loads(line)
            if not isinstance(message,dict) or message.get('jsonrpc')!='2.0' or not isinstance(message.get('method'),str):
                raise ValueError('invalid JSON-RPC request')
            if 'id' not in message: continue
            value=server.handle(message)
            result={'jsonrpc':'2.0','id':message['id'],'result':value}
        except Exception as exc:
            code=-32700 if isinstance(exc,json.JSONDecodeError) else -32601 if isinstance(exc,LookupError) else -32602
            result={'jsonrpc':'2.0','id':message.get('id') if isinstance(message,dict) else None,
                    'error':{'code':code,'message':str(exc)}}
        sink.write(json.dumps(result,ensure_ascii=False)+'\n');sink.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/agent_reduce_sum_thinking.json')
    args=parser.parse_args()
    serve(ToolServer(args.config),sys.stdin,sys.stdout)


if __name__=='__main__': main()
