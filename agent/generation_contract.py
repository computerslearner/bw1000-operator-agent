"""Contract-only source delivery and hash-bound local edits. No candidate execution."""
import ast,hashlib,json,re
from agent.advisor import Advisor
from agent.source_preflight import validate_sources
from optimization.candidates import SOURCE_LIMIT

POLICY='contract_source_v6'
SYSTEM="""从数学契约独立编写一个完整可编辑的 TileLang BW1000 模块。只输出 Python 源码，不要正文推敲、Markdown或JSON。不得检索/导入工程内核、现成目标实现或整题库；无同题示例。build(*shape_axes, block=..., threads=...) 返回接受(*inputs, output)的已编译可调用内核，输出由调用者分配。自行实现索引、搬移、循环、掩码、累加、合同舍入与写回。速度不是门槛。import torch仅用于设备架构和空工作区元数据，不得计算参考输出。使用通用平台API。建议结束注释# END_GENERATED_MODULE，但交付依赖stop、完整AST/唯一build/接口及实机校验，不能用注释替代正确性。"""
EDIT_SYSTEM="""修复你本次生成的完整父源码。只返回JSON对象：{\"parent_source_sha256\":\"提供的完整父源码SHA256\",\"edits\":[{\"old\":\"精确匹配且在父源码只出现一次的原片段\",\"new\":\"模型写的替换片段\"}]}。1至4个不重叠替换，保留缩进和换行，禁止省略号。依据同一份反例/编译反馈定位语句或函数，自行提出修正。系统只核验父哈希和唯一应用，重建完整源码后重新编译并检验全部合同。不得改变数值、签名或使用目标库回退。无Markdown或额外解释。"""

def source_text(content,transport=None):
 if transport=="projection_source_sections_v1":
  from agent.projection_source_sections import decode
  return decode(content)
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
  prepared=first_request_payload(payload,self.config.get("generation_first_draft"))
  semantics = self.config.get("generation_semantic_guidance")
  if semantics is not None:
   if semantics != "public_v1":
    raise ValueError("unsupported generation_semantic_guidance")
   if "previous_result" not in prepared:
    from agent.first_draft import semantic_guidance
    prepared = {**prepared, "generation_semantics": semantic_guidance(prepared["task"]["task_key"])}
  if self.config.get("generation_transport")=="projection_source_sections_v1":
   if prepared["task"]["task_key"]!="matmul_bias_silu_v1":raise ValueError("source sections require matrix fusion task")
   protocol = "Return all ordered verbatim source sections specified by the system instruction."
   prepared = {**prepared, "output_protocol": protocol}
   if "previous_result" in prepared:
    prepared["previous_result"] = {**prepared["previous_result"], "instruction": protocol + " Fix the reported failure and preserve the caller ABI."}
  if self.config.get("generation_channel_control") in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
   from agent.generation_source_channel import specification
   limits=specification(self.config)
   prepared={**prepared,"source_channel":{"name":self.config["generation_channel_control"],**{k:v for k,v in limits.items() if k!="regex"}}}
  return super().request_data(prepared)
 def __init__(self,config):
  if config.get("generation_transport")=="projection_source_sections_v1":
   if config.get("generation_channel_control") in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
    raise ValueError("bounded source requires the whole-module transport")
   from agent.projection_source_sections import INSTRUCTION,SCHEMA
   super().__init__(config,system=INSTRUCTION,response_schema=SCHEMA)
  else:
   system=SYSTEM
   if config.get("generation_channel_control") in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
    from agent.generation_source_channel import specification
    limits=specification(config)
    if config.get("generation_channel_control")=="bounded_python_v3":
     system+=f" 本配置正文使用ASCII，只受整份源码{limits['max_source_bytes']}字节上限约束，不限制行长或行数。import torch独占首行。完整编写Python语法，保留括号、逗号、缩进和算术表达式，允许正常换行。只写一个完整模块，末行# END_GENERATED_MODULE，其余不写注释或讲解。"
    else:
     limit=limits["max_body_lines"]
     system+=f" 本配置最终正文使用ASCII，import torch独占首行，随后至多{limit}个短Python正文行。只编写一个完整模块。使用独立的短语句，必要时对参数换行。仅末行写# END_GENERATED_MODULE，其余位置不写注释或讲解。"
   super().__init__(config,system=system)
 def parse_response(self,raw,request_bytes):
  text,usage=self.decode_response(raw,request_bytes)
  if self.config.get("generation_channel_control") in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
   from agent.generation_source_channel import validate
   usage["source_channel"]=validate(text,self.config)
  body,receipt=source_text(text,self.config.get('generation_transport'))
  usage['source_transport']=receipt
  return source_bundle(body),usage

class LocalEditAdvisor(Advisor):
    def __init__(self, config, source):
        schema = None
        if config.get("generation_repair") == "projection_adaptive_edits_v1":
            item = {"type":"object","additionalProperties":False,"required":["old","new"],
                    "properties":{"old":{"type":"string"},"new":{"type":"string"}}}
            schema = {"type":"object","additionalProperties":False,"required":["parent_source_sha256","edits"],
                      "properties":{"parent_source_sha256":{"type":"string","enum":[hashlib.sha256(source.encode()).hexdigest()]},
                                    "edits":{"type":"array","minItems":1,"maxItems":4,"items":item}}}
        super().__init__(config, system=EDIT_SYSTEM,response_schema=schema)
        self.source = source

    def parse_response(self, raw, request_bytes):
        text, usage = self.decode_response(raw, request_bytes)
        prefix_chars = 0
        try:
            proposal = json.loads(text)
        except json.JSONDecodeError:
            starts = list(re.finditer(r'(?m)^\{', text))
            if len(starts) != 1:
                raise
            prefix_chars = starts[0].start()
            if not text[:prefix_chars].strip() or '"parent_source_sha256"' in text[:prefix_chars]:
                raise
            proposal = json.loads(text[prefix_chars:])
        rebuilt, self.patch_receipt = apply_edits(self.source, proposal)
        if prefix_chars:
            self.patch_receipt['response_prefix_chars'] = prefix_chars
        return source_bundle(rebuilt), usage
