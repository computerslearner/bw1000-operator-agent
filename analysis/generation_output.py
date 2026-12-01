"""AST-based response diagnostics, never a source repair or acceptance bypass."""
import ast,hashlib,io,json,re,tokenize

def _module(text):
 try:tree=ast.parse(text)
 except (SyntaxError,ValueError):return None,False
 build=sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='build' for n in tree.body)
 omitted=any(isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and n.value.value is Ellipsis for n in ast.walk(tree))
 return tree,build==1 and not omitted

def _offset(lines,line):return sum(len(s) for s in lines[:line-1])
def classify_reply(raw,mode='python_module'):
 result={'unknown':raw is None,'finish_reason':None,'truncation_observed':False,'content_chars':None,'content_bytes':None,'reasoning_chars':None,'first_python_statement_offset':None,'first_complete_module_offset':None,'structural_complete_module':False,'strict_complete_module':False,'end_marker':False,'ast_valid':False,'offset_domain':'raw_content' if mode=='python_module' else 'decoded_source','envelope_valid':True,'suffix_scan_is_diagnostic_only':True}
 if raw is None:return result
 choice=(raw.get('choices') or [{}])[0];message=choice.get('message') or {};text=message.get('content');finish=choice.get('finish_reason');usage=raw.get('usage') or {}
 result.update(finish_reason=finish,truncation_observed=finish=='length',reasoning_chars=len(message.get('reasoning') or message.get('reasoning_content') or ''),usage=usage)
 if not isinstance(text,str):result['envelope_valid']=False;return result
 result.update(content_chars=len(text),content_bytes=len(text.encode()),content_sha256=hashlib.sha256(text.encode()).hexdigest(),prefix_import_torch=text.startswith('import torch\n'))
 source=text
 if mode in ('module_json','source_lines_json'):
  try:
   data=json.loads(text)
   if mode=='module_json':
    if set(data)!={'source'} or not isinstance(data['source'],str):raise ValueError()
    source=data['source']
   else:
    lines=data['source_lines']
    if set(data)!={'source_lines'} or not isinstance(lines,list) or not 3<=len(lines)<=2048 or any(not isinstance(x,str) or '\n' in x or '\r' in x for x in lines) or lines[-1]!='# END_GENERATED_MODULE':raise ValueError()
    source='\n'.join(lines)+'\n'
  except (ValueError,TypeError,KeyError):result['envelope_valid']=False;return result
 elif mode!='python_module':result['envelope_valid']=False;return result
 offset=0
 if mode!='source_lines_json':
  offset=len(source)-len(source.lstrip());source=source.strip()
  if source.startswith('```'):
   match=re.fullmatch(r'```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```',source,flags=re.I|re.S)
   if not match:result['envelope_valid']=False;return result
   offset+=match.start(1);source=match.group(1)
 result.update(source_chars=len(source),source_sha256=hashlib.sha256(source.encode()).hexdigest(),end_marker=source.rstrip().endswith('# END_GENERATED_MODULE'))
 tree,complete=_module(source);result.update(ast_valid=tree is not None,structural_complete_module=complete and result['end_marker'])
 if complete:
  position=offset+_offset(source.splitlines(True),tree.body[0].lineno)
  result['first_python_statement_offset']=position
  if result['end_marker']:result['first_complete_module_offset']=position
 else:
  lines=source.splitlines(True);strings=[]
  try:
   for token in tokenize.generate_tokens(io.StringIO(source).readline):
    if token.type==tokenize.STRING:strings.append((token.start[0],token.end[0]))
  except (tokenize.TokenError,IndentationError,SyntaxError):result['token_scan_partial']=True
  candidates=[]
  for number,line in enumerate(lines,1):
   if not line.strip() or line[0].isspace() or any(a<=number<=b for a,b in strings):continue
   try:one=ast.parse(line)
   except (SyntaxError,ValueError):continue
   if len(one.body)==1 and isinstance(one.body[0],(ast.Import,ast.ImportFrom)):candidates.append(_offset(lines,number))
  if candidates:result['first_python_statement_offset']=offset+candidates[0]
  result['suffix_scan_candidate_count']=len(candidates)
  for start in candidates[:64]:
   _,valid=_module(source[start:])
   if valid and result['end_marker']:result['first_complete_module_offset']=offset+start;break
 result['strict_complete_module']=result['envelope_valid'] and result['structural_complete_module'] and finish=='stop'
 if result['first_python_statement_offset'] is not None and result['offset_domain']=='raw_content':result['first_python_statement_byte_offset']=len(text[:result['first_python_statement_offset']].encode())
 return result
