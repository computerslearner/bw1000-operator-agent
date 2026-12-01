"""Expose only visible counterexamples and source locations from this model lineage."""
import ast,hashlib

def locations(files):
 result=[]
 for name,source in files.items():
  try:tree=ast.parse(source)
  except SyntaxError:continue
  lines=source.splitlines()
  for n in ast.walk(tree):
   if isinstance(n,(ast.For,ast.Assign,ast.AnnAssign,ast.Subscript)):
    result.append({'file':name,'line':n.lineno,'kind':type(n).__name__,'text':lines[n.lineno-1][:280]})
 return sorted({(r['file'],r['line']):r for r in result}.values(),key=lambda r:(r['file'],r['line']))[:28]

def augment(feedback,state,previous):
 feedback['source_locations']=locations(feedback.get('prior_files',{}))
 feedback['parent_source_hashes']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in feedback.get('prior_files',{}).items()}
 feedback['counterexample_scope']='Only visible development examples below; evaluator-only extra input details and labels are excluded.'
 if state.get('independent_validation'):
  from agent.generation_evidence import checked,read
  receipt=read(checked(state['independent_validation']))
  if receipt['candidate']!=state.get('candidate'):raise ValueError('counterexample feedback candidate mismatch')
  if receipt.get('visible_failure'):
   feedback['visible_counterexample']=receipt['visible_failure']
   feedback['counterexample_interpretation']=('Observed legal input violates the original numerical contract; inspect your own source locations and arithmetic against the unchanged reference. Candidate intermediate values remain unknown. No corrected kernel is supplied.' if receipt['visible_failure'].get('kind')=='visible_precision_boundary' else 'For a legal one-hot input, the contract output is one. Observed values reveal a missed/repeated coefficient. Inspect your loop bounds and subscript expressions at source_locations; no corrected algorithm is supplied.')
 feedback['instruction']='Return a complete corrected original source or the explicitly requested parent-bound local edits. Preserve dtype boundaries, all shapes, output ownership and original tolerance; speed is irrelevant.'
 return feedback
