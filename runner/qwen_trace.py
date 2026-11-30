"""Controlled real-weight Qwen2.5-7B inference, module geometry and asynchronous activity."""
import argparse,collections,hashlib,json,os,sys,time
from pathlib import Path


def run(root,profile=False):
    import torch,transformers
    from transformers import AutoTokenizer,Qwen2ForCausalLM
    from runner.process import save
    from runner.device import verify_assigned_device
    from runner.environment import pci_load_window
    from runner.observation import digest
    from runner.profile import TraceControl
    protocol=json.loads((root/"protocol.json").read_bytes());spec=protocol["inference"]
    out=root/("inference-profile" if profile else "inference");out.mkdir(exist_ok=True)
    if (out/"intent.json").exists():raise ValueError("inference observation already dispatched")
    save(out/"intent.json",{"protocol_sha256":digest(root/"protocol.json"),"unix":time.time(),"profile":profile})
    os.sched_setaffinity(0,[16]);torch.set_num_threads(1)
    device=verify_assigned_device()
    if device["pci_bus_id"]!=protocol["pci"]:raise ValueError("inference PCI changed")
    torch.manual_seed(17);torch.backends.cuda.matmul.allow_tf32=False
    modeldir=Path(spec["model_directory"])
    start=time.perf_counter()
    model=Qwen2ForCausalLM.from_pretrained(str(modeldir),torch_dtype=torch.bfloat16,attn_implementation="eager",local_files_only=True).eval().to("cuda")
    tokenizer=AutoTokenizer.from_pretrained(str(modeldir),local_files_only=True)
    torch.cuda.synchronize();load_seconds=time.perf_counter()-start
    source=Path(sys.modules[Qwen2ForCausalLM.__module__].__file__)
    (out/"modeling_qwen2.py").write_bytes(source.read_bytes())
    requests=[];hooks=[];calls=[];current={};stacks={}
    wanted=(torch.nn.Linear,)
    def tensorinfo(value):
        if isinstance(value,torch.Tensor):return {"shape":list(value.shape),"dtype":str(value.dtype),"stride":list(value.stride()),"contiguous":value.is_contiguous()}
        if isinstance(value,(tuple,list)):return [tensorinfo(x) for x in value if isinstance(x,torch.Tensor)]
        return None
    def before(name):
        def hook(module,args):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record();stacks.setdefault(name,[]).append((time.perf_counter_ns(),a,b,tensorinfo(args)))
        return hook
    def after(name):
        def hook(module,args,output):
            host,a,b,inputs=stacks[name].pop();b.record()
            calls.append({**current,"module":name,"class":module.__class__.__name__,"inputs":inputs,"output":tensorinfo(output),"weight":tensorinfo(getattr(module,"weight",None)),"bias":tensorinfo(getattr(module,"bias",None)),"host_enqueue_us":(time.perf_counter_ns()-host)/1000,"start":a,"end":b})
        return hook
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.Linear) or module.__class__.__name__ in ("Qwen2RMSNorm","Qwen2MLP","Qwen2Attention","Qwen2DecoderLayer"):
            hooks.extend([module.register_forward_pre_hook(before(name)),module.register_forward_hook(after(name))])
    control=TraceControl() if profile else None
    with torch.inference_mode():
        # Warmup is excluded from the retained request trace.
        prompt=tokenizer.encode(spec["prompt"],add_special_tokens=False)
        warm=torch.tensor([prompt[:8]],device="cuda")
        model(warm,use_cache=True,num_logits_to_keep=1);torch.cuda.synchronize();calls.clear()
        selected=spec["prompt_lengths"][:1] if profile else spec["prompt_lengths"]
        for length in selected:
            for repeat in range(1 if profile else spec["repeats"]):
                token_ids=(prompt*((length+len(prompt)-1)//len(prompt)))[:length]
                x=torch.tensor([token_ids],device="cuda",dtype=torch.long)
                past=None;generated=[];phases=[];torch.cuda.synchronize()
                if control:control.start(f"qwen-L{length}-rep{repeat}")
                request_start=time.perf_counter_ns()
                for step in range(spec["decode_steps"]+1):
                    stage="prefill" if step==0 else "decode"
                    current.clear();current.update(request_id=f"L{length}-R{repeat}",stage=stage,step=step,context_length=length+max(step-1,0),query_tokens=length if step==0 else 1)
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record();host=time.perf_counter_ns()
                    output=model(x,past_key_values=past,use_cache=True,num_logits_to_keep=1)
                    nxt=output.logits[:,-1,:].argmax(-1,keepdim=True);past=output.past_key_values;x=nxt
                    enqueue=(time.perf_counter_ns()-host)/1000;b.record()
                    phases.append({**current,"host_enqueue_us":enqueue,"start":a,"end":b})
                    generated.append(nxt)
                torch.cuda.synchronize();request_wall=(time.perf_counter_ns()-request_start)/1000
                if control:control.stop()
                for row in phases:row["device_stream_elapsed_us"]=row.pop("start").elapsed_time(row.pop("end"))*1000
                for row in calls:
                    if "start" in row:row["device_stream_elapsed_us"]=row.pop("start").elapsed_time(row.pop("end"))*1000
                requests.append({"request_id":f"L{length}-R{repeat}","input_ids":token_ids,"input_sha256":hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),"generated_ids":[int(v.item()) for v in generated],"prompt_tokens":length,"decode_forwards":spec["decode_steps"],"generated_tokens":len(generated),"synchronized_wall_us":request_wall,"phases":phases})
                save(out/"requests.json",requests);save(out/"module-calls.json",calls)
                print('request',length,repeat,request_wall,flush=True)
                del output,past,x,generated
    for hook in hooks:hook.remove()
    result={"status":"captured","model":"Qwen/Qwen2.5-7B","weights_manifest_sha256":digest(modeldir/"hlk-model-manifest.json"),"config_sha256":digest(modeldir/"config.json"),"transformers":transformers.__version__,"torch":torch.__version__,"dtype":"BF16","attention":"eager","model_layers":len(model.model.layers),"modeling_source_sha256":digest(source),"device":device,"load_seconds":load_seconds,"requests":len(requests),"module_calls":len(calls),"profiled":profile,"normal_benchmark":False,"sample_scope":"controlled repeated prose token prefixes, batch1, greedy argmax, static loop and cache, no production scheduler","time_denominators":{"request_wall":"forward loop + argmax + final synchronize; excludes load, warmup, tokenization and transfer","module_share":"leaf module event elapsed / sum leaf module event elapsed per stage; disjoint leaf scopes only; event timing includes hook/host gaps and is not kernel-active time","host_enqueue":"Python module enqueue duration, no per-module synchronize","device_stream":"events in the current stream; asynchronous diagnostics, no pure-kernel latency claim"},"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"load_after":pci_load_window(device["pci_bus_id"],samples=5)}
    save(out/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--profile",action="store_true");a=p.parse_args();run(a.root.resolve(),a.profile)
