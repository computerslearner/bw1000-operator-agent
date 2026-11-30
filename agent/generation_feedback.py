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
 return feedback
