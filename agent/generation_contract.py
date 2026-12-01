"""Contract-only source delivery and hash-bound local edits. No candidate execution."""
import ast,hashlib,json,re
from agent.advisor import Advisor
from agent.source_preflight import validate_sources
from optimization.candidates import SOURCE_LIMIT

POLICY='contract_source_v6'
SYSTEM="""从数学契约独立编写一个完整可编辑的 TileLang BW1000 模块。只输出 Python 源码，不要正文推敲、Markdown或JSON。不得检索/导入工程内核、现成目标实现或整题库；无同题示例。build(*shape_axes, block=..., threads=...) 返回接受(*inputs, output)的已编译可调用内核，输出由调用者分配。自行实现索引、搬移、循环、掩码、累加、合同舍入与写回。速度不是门槛。import torch仅用于设备架构和空工作区元数据，不得计算参考输出。使用通用平台API。建议结束注释# END_GENERATED_MODULE，但交付依赖stop、完整AST/唯一build/接口及实机校验，不能用注释替代正确性。"""
EDIT_SYSTEM="""修复你本次生成的完整父源码。只返回JSON对象：{\"parent_source_sha256\":\"提供的完整父源码SHA256\",\"edits\":[{\"old\":\"精确匹配且在父源码只出现一次的原片段\",\"new\":\"模型写的替换片段\"}]}。1至4个不重叠替换，保留缩进和换行，禁止省略号。依据同一份反例/编译反馈定位语句或函数，自行提出修正。系统只核验父哈希和唯一应用，重建完整源码后重新编译并检验全部合同。不得改变数值、签名或使用目标库回退。无Markdown或额外解释。"""

def source_text(content,transport=None):
 if transport not in (None,'whole_file_fence_v1'):raise ValueError('unsupported source transport')
 if not isinstance(content,str) or not content or len(content.encode())>SOURCE_LIMIT:raise ValueError('missing or oversized complete source')
 body=content;prefix=suffix=''
 if transport=='whole_file_fence_v1' and content.lstrip(' \t\r\n').startswith('```'):
  match=re.fullmatch(r'(?P<prefix>[ \t\r\n]*```(?:python|py)?[ \t]*\r?\n)(?P<body>[\s\S]*\r?\n)(?P<suffix>```[ \t\r\n]*)',content,flags=re.I)
  if match is None or re.search(r'^[ \t]*```',match['body'],flags=re.M):raise ValueError('expected one complete whole-file Python fence, no prose or suffix salvage')
  prefix,body,suffix=match['prefix'],match['body'],match['suffix']
 receipt={'transport':transport or 'raw_v6','envelope':'one_whole_python_fence' if prefix else 'raw','raw_sha256':hashlib.sha256(content.encode()).hexdigest(),'source_sha256':hashlib.sha256(body.encode()).hexdigest(),'excluded_prefix':prefix,'excluded_suffix':suffix,'excluded_protocol_bytes':len(prefix.encode())+len(suffix.encode()),'source_bytes_added':0}
 return body,receipt

MODULES = {"torch", "tilelang", "tilelang.language", "tvm", "tvm.target", "tvm.tir", "math"}
HOST_IMPORTS = {"typing": {"Any", "Callable", "Tuple"}, "__future__": {"annotations"}, "functools": {"lru_cache"}}


def check_source_imports(tree):
    cache_aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            allowed = all(a.name in MODULES or a.name == "functools" for a in node.names)
            cache_aliases.update(a.asname or a.name for a in node.names if a.name == "functools")
        elif isinstance(node, ast.ImportFrom):
            symbols = {a.name for a in node.names}
            allowed = (not node.level and "*" not in symbols and
                       (node.module in MODULES or symbols <= HOST_IMPORTS.get(node.module, set())))
        else:
            continue
        if not allowed:
            raise ValueError(f"unapproved import on line {node.lineno}: {ast.unparse(node)}. "
                             f"Allowed modules: {sorted(MODULES)}; supported host symbols: {HOST_IMPORTS}.")
    if cache_aliases:
        allowed_uses = {n.value for n in ast.walk(tree)
                        if isinstance(n, ast.Attribute) and n.attr == "lru_cache"}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id in cache_aliases and n not in allowed_uses:
                raise ValueError(f"only functools.lru_cache is supported on line {n.lineno}")


def source_bundle(content,*,transport=None):
 if not isinstance(content,str) or not content or len(content.encode())>SOURCE_LIMIT:raise ValueError('missing or oversized complete source')
 content,_=source_text(content,transport)
 # No source completion, marker insertion, prose extraction or length salvage.
 tree=ast.parse(content);builds=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='build']
 if len(builds)!=1 or not isinstance(builds[0],ast.FunctionDef):raise ValueError('source needs exactly one synchronous build')
 validate_sources({'generated.py':content.encode()},'generated.py')
 check_source_imports(tree)
 for node in ast.walk(tree):
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in {'eval','exec','__import__','open'}:raise ValueError('dynamic source/answer lookup is forbidden')
 aliases={}
 for node in ast.walk(tree):
  if isinstance(node,ast.Import):
   for name in node.names:aliases[name.asname or name.name.split('.')[0]]=name.name if name.asname else name.name.split('.')[0]
  elif isinstance(node,ast.ImportFrom):
   for name in node.names:aliases[name.asname or name.name]=(node.module or '')+'.'+name.name
 def fullname(node):
  if isinstance(node,ast.Name):return aliases.get(node.id,node.id)
  if isinstance(node,ast.Attribute):
   base=fullname(node.value)
   return base+'.'+node.attr if base else None
  return None
 for node in ast.walk(tree):
  if isinstance(node,ast.Call):
   name=fullname(node.func)
   if name and name.startswith('torch.') and name not in {'torch.cuda.get_device_properties','torch.empty','torch.empty_like','torch.device'}:raise ValueError('torch computations/target library fallback forbidden; metadata only')
   if name and name.startswith('tilelang.') and not (name=='tilelang.compile' or name.startswith('tilelang.language.')):raise ValueError('only generic TileLang language/compile primitives allowed')
 return {'entry':'generated.py','files':[{'path':'generated.py','content':content}],'build_notes':'Original model source under stop/AST/entry v6 contract','reason':'Independent contract-only generation or model local edit'}

def apply_edits(source,proposal):
 expected=hashlib.sha256(source.encode()).hexdigest()
 if not isinstance(proposal,dict) or set(proposal)!={'parent_source_sha256','edits'} or proposal['parent_source_sha256']!=expected:raise ValueError('point edit parent source hash mismatch')
 edits=proposal['edits']
 if not isinstance(edits,list) or not 1<=len(edits)<=4:raise ValueError('point edit count outside 1..4')
 spans=[]
 for edit in edits:
  if not isinstance(edit,dict) or set(edit)!={'old','new'} or any(not isinstance(edit[k],str) for k in edit):raise ValueError('invalid point edit')
  old,new=edit['old'],edit['new']
  if not old or old==new or source.find(old)!=source.rfind(old):raise ValueError('point edit must change a uniquely matched original span')
  start=source.index(old);spans.append((start,start+len(old),new))
 spans.sort()
 if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):raise ValueError('overlapping point edits')
 rebuilt=source
 for start,end,new in reversed(spans):rebuilt=rebuilt[:start]+new+rebuilt[end:]
 source_bundle(rebuilt)
 return rebuilt,{'parent_source_sha256':expected,'rebuilt_source_sha256':hashlib.sha256(rebuilt.encode()).hexdigest(),'applications':1,'edits':len(spans),'complete_source_static_validation':True,'manual_source_bytes':0}

class ContractSourceAdvisor(Advisor):
 def request_data(self,payload):
  from agent.first_draft import first_request_payload
  return super().request_data(first_request_payload(payload,self.config.get('generation_first_draft')))
 def __init__(self,config):super().__init__(config,system=SYSTEM)
 def parse_response(self,raw,request_bytes):
  text,usage=self.decode_response(raw,request_bytes);body,receipt=source_text(text,self.config.get('generation_transport'));usage['source_transport']=receipt;return source_bundle(body),usage

class LocalEditAdvisor(Advisor):
 def __init__(self,config,source):super().__init__(config,system=EDIT_SYSTEM);self.source=source
 def parse_response(self,raw,request_bytes):
  text,usage=self.decode_response(raw,request_bytes);rebuilt,self.patch_receipt=apply_edits(self.source,json.loads(text));return source_bundle(rebuilt),usage
