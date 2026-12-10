"""Small typed repair diagnostics; never execute or rewrite a model response."""
import json,re
from pathlib import Path

def compiler_messages(path):
    """Keep compiler messages; the export worker also emits its binary package on stdout."""
    with path.open(encoding="utf-8", errors="replace") as stream:
        return "".join(line for line in stream if not line.startswith("HCU_DEVICE_PACKAGE="))


def compiler_excerpt(text):
    lines = text.splitlines()
    errors = [i for i, line in enumerate(lines)
              if any(x in line for x in ("Error:", "error:", "Assertion", "Immutable variable"))]
    if errors:
        indices = sorted({j for i in errors[-4:] for j in range(max(0, i-3), min(len(lines), i+3))})
        return "\n".join(lines[i] for i in indices)[-3000:]
    warnings = [line.split("Warning:", 1)[1].strip() for line in lines if "Warning:" in line]
    if warnings:
        return "\n".join(dict.fromkeys(warnings))[:1800]
    return "\n".join(lines[-15:])[-1800:]


def timeout_shapes(path, text):
    from optimization.compile_progress import summarize
    process_file = path.with_name("process.json")
    request_file = path.with_name("request.json")
    if not (process_file.is_file() and request_file.is_file()):
        return None
    process = json.loads(process_file.read_bytes())
    if process.get("status") != "timed_out" or process.get("output_truncated"):
        return None
    cases = json.loads(request_file.read_bytes())["cases"]
    progress = summarize(text, [row["key"] for row in cases])
    if progress is not None:
        progress["worker_seconds"] = process["seconds"]
        progress["scope"] = "Cumulative export worker deadline. Inspect the source branch selected by the active shape. Completed times include build and launch graph export."
    return progress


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
 paths=sorted(previous.glob('evaluation-*/compile/process.log'))
 logs=[compiler_messages(log) for log in paths]
 for path, text in zip(paths, logs):
  progress = timeout_shapes(path, text)
  if progress is not None:
   feedback["compile_timeout"] = progress
 diagnostics=[excerpt for text in logs if (excerpt:=compiler_excerpt(text))]
 feedback['compiler_diagnostics']=diagnostics
 config_path=state.get('config',{}).get('path')
 targeted=None
 if config_path:
  model=json.loads(Path(config_path).read_bytes())['model']
  if (model.get("generation_transport") == "projection_source_sections_v1"
      and not feedback.get("prior_files") and choices[0].get("finish_reason") == "stop"):
   from agent.projection_source_sections import decode
   try:
    source, _ = decode(text)
   except (SyntaxError, ValueError):
    pass
   else:
    feedback["prior_files"] = {"generated.py": source}
  targeted=model.get('generation_feedback')
  if targeted in ('source_v2','ownership_v1'):
   from agent.generation_source_diagnostics import rejected_module_feedback
   rejected_module_feedback(feedback,state,raw,model)
 if targeted in ('targeted_v1','source_v2','ownership_v1','device_overload_v1'):
  feedback['targeted_api_hints']=api_hints(feedback.get('prior_files',{}),'\n'.join(diagnostics)+'\n'+str(state.get('error','')))
  feedback['numeric_diagnostic_note']='first_violation is first actual tolerance failure; worst_position is maximum absolute error and may pass tolerance. Candidate intermediate values are unknown unless explicitly observed.'
 if targeted in ('targeted_v1','source_v2','ownership_v1','device_overload_v1') and (previous/'normalized.json').is_file():
  from agent.generation_source_diagnostics import compiler_feedback
  sources={v['path']:v['content'] for v in json.loads((previous/'normalized.json').read_bytes())['files']}
  if sources==feedback.get('prior_files'):
   for raw_log in logs:
    if targeted=='ownership_v1' and state.get('evaluation'):
     from agent.generation_parallel_writes import parallel_write_feedback
     evidence=parallel_write_feedback(sources,raw_log,feedback.get('failures',[]))
     if evidence:
      feedback['parallel_write_feedback']=evidence
    if targeted == 'targeted_v1' and 'Unsupported argument type for to_buffer_region' not in raw_log:
     continue
    report=compiler_feedback(sources,raw_log)
    if targeted in ('targeted_v1','device_overload_v1'):
     copy_literal = any(m['kind']=='literal_copy_source' for m in report['matches'])
     half_max = targeted == 'device_overload_v1' and half_max_overload(report)
     if not (copy_literal or half_max):
      continue
     if half_max:
      report['precision_hint'] = (
          'The generated HIP call selected max with two __half operands and Clang reported an ambiguous overload. '
          'Check the operand types at this call. If widening the comparison, preserve every contract rounding '
          'before the comparison and convert the output to its required dtype. Validate tails and finite boundary inputs.'
      )
    if report['compiler_error']:
     feedback['source_compiler_feedback']=report
     if report['matches'] and report['matches'][0]['kind']=='indexed_scalar_write':
      feedback['targeted_api_hints']=[h for h in feedback['targeted_api_hints'] if h['kind']!='reduction_buffer']
     break
 return feedback

def half_max_overload(report):
    error = report.get('device_compiler_error', {})
    site = report.get('device_instantiation_site', {})
    return (error.get('file') == '__clang_hip_cmath.h'
            and "call to '__test' is ambiguous" in error.get('message', '')
            and re.search(r"function template 'max' \[with __T1 = __half, __T2 = __half\]",
                          site.get('message', '')) is not None)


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
