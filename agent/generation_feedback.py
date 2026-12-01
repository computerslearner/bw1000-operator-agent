"""Small typed repair diagnostics; never execute or rewrite a model response."""
import json,re
from pathlib import Path

def classify(stage,raw,error):
 choices=raw.get('choices') if isinstance(raw,dict) else None
 if isinstance(choices,list) and choices and choices[0].get('finish_reason')=='length':return 'truncation'
 if error and any(x in error for x in ('SyntaxError','IndentationError','TabError')):return 'syntax'
 if stage=='register':return 'source_structure'
 if stage=='evaluate':return 'compile_or_execution'
 return 'response_format'

def add_feedback(feedback,state,previous):
 raw=json.loads((previous/'response.json').read_bytes());kind=classify(state['stage'],raw,state.get('error'))
 if state.get('evaluation'):kind='numerical_or_lifecycle'
 feedback['failure_category']=kind
 # Preserve a malformed raw module as data for syntax repair; do not manufacture code.
 choices=raw.get('choices') or [{}];message=choices[0].get('message') or {};text=message.get('content')
 if not feedback.get('prior_files') and isinstance(text,str) and len(text.encode())<=131072:
  try:data=json.loads(text)
  except (ValueError,TypeError):data={}
  if isinstance(data,dict) and isinstance(data.get('source'),str):feedback['prior_files']={'generated.py':data['source']}
  elif isinstance(data,dict) and isinstance(data.get('source_lines'),list) and all(isinstance(x,str) for x in data['source_lines']):feedback['prior_files']={'generated.py':'\n'.join(data['source_lines'])+'\n'}

 messages={
 'truncation':'The response was truncated. Restart a complete compact module; do not continue a partial fragment. Final channel contains only Python, without discussion.',
 'syntax':'Correct the precise Python syntax/indentation error. Return the entire module, do not return a patch.',
 'source_structure':'Return a complete module with top-level build and the required END_GENERATED_MODULE marker; preserve all executable source.',
 'compile_or_execution':'Use only supported target APIs and valid lexical scopes; address the first causal compiler error, not generic wrapper frames.',
 'numerical_or_lifecycle':'Preserve exact intermediate dtype roundings, output coverage and input/old-output ownership; fix the reported failing case.',
 'response_format':'Return only one complete Python module. No prose, JSON, continuation or omitted functions.'}
 feedback['instruction']=messages[kind]+' End the module with # END_GENERATED_MODULE.'
 # Prefer causal lines and adjoining source location; bounded context avoids resending entire compiler logs.
 diagnostics=[]
 for log in sorted(previous.glob('evaluation-*/compile/process.log')):
  lines=log.read_text(errors='replace').splitlines();indices=[i for i,s in enumerate(lines) if any(k in s for k in ('Error:','error:','Assertion','Immutable variable'))]
  excerpts=[]
  for i in indices[-4:]:excerpts.extend(lines[max(0,i-3):min(len(lines),i+3)])
  diagnostics.append('\n'.join(excerpts)[-3000:] or '\n'.join(lines[-15:])[-1800:])
 feedback['compiler_diagnostics']=diagnostics
 config_path=state.get('config',{}).get('path')
 targeted=None
 if config_path:
  model=json.loads(Path(config_path).read_bytes())['model']
  targeted=model.get('generation_feedback')
  if targeted=='source_v2':
   from agent.generation_source_diagnostics import rejected_module_feedback
   rejected_module_feedback(feedback,state,raw,model)
 if targeted in ('targeted_v1','source_v2'):
  feedback['targeted_api_hints']=api_hints(feedback.get('prior_files',{}),'\n'.join(diagnostics)+'\n'+str(state.get('error','')))
  feedback['numeric_diagnostic_note']='first_violation is first actual tolerance failure; worst_position is maximum absolute error and may pass tolerance. Candidate intermediate values are unknown unless explicitly observed.'
 if targeted=='source_v2' and (previous/'normalized.json').is_file():
  from agent.generation_source_diagnostics import compiler_feedback
  sources={v['path']:v['content'] for v in json.loads((previous/'normalized.json').read_bytes())['files']}
  if sources==feedback.get('prior_files'):
   for log in sorted(previous.glob('evaluation-*/compile/process.log')):
    report=compiler_feedback(sources,log.read_text(errors='replace'))
    if report['compiler_error']:
     feedback['source_compiler_feedback']=report
     if report['matches'] and report['matches'][0]['kind']=='indexed_scalar_write':
      feedback['targeted_api_hints']=[h for h in feedback['targeted_api_hints'] if h['kind']!='reduction_buffer']
     break
 return feedback

def api_hints(files,error):
    """Locate applicable failing API calls without supplying an operator implementation."""
    hints=[]
    for name,source in files.items():
        for number,line in enumerate(source.splitlines(),1):
            common={'file':name,'line':number,'source':line[:300]}
            if 'T.reduce_sum' in line or 'T.reduce_max' in line:
                if 'BufferLoad' in error or "has no attribute 'shape'" in error:
                    hints.append({**common,'kind':'reduction_buffer','argument':'dst','hint':'src and dst must be Buffer/region objects. An indexed scalar is a BufferLoad, not a reduction destination. Inspect the second argument and its shape.'})
                if 'no available layout found' in error or 'Inconsistent layouts' in error:
                    hints.append({**common,'kind':'reduction_layout','argument':'src/dst layout','hint':'Reduction inference depends on source extent, parallel mapping and threads. Buffer-valid alone is insufficient. Use a proven bounded fragment extent with initialized padding; test the failing shape. No universal layout guarantee.'})
            if ('T.sblock_attr' in line or 'T.import_source' in line) and 'T.sblock' in error:
                hints.append({**common,'kind':'sblock_scope','argument':'enclosing frame','hint':'T.sblock_attr requires an active block frame. T.Kernel supplies one in this installed version; a bare PrimFunc body does not. T.import_source internally uses block attributes too: inspect its enclosing scope. Do not infer the API is unavailable from an out-of-frame error.'})
    return hints[:8]
