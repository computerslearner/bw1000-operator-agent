import csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import torch
from kernels.hcu.reduce_sum_fp32 import build
from runner.observation import saved_inputs,check_observed_call
from runner.weekly import make_timed_calls
from runner.weekly_op02 import TASK
from runner.device import verify_assigned_device
from runner.device_pool import choose,scan,MASKS
from runner.timing import benchmark_weekly_pair
from runner.profile import TraceControl,trace_calls

base=Path(os.environ["R06_DIR"])
out=base/"measurement"
mode=sys.argv[1]
def save(name,value):
    with (out/name).open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if mode.startswith("window-"):
    env={k:v for k,v in os.environ.items() if k not in MASKS}
    devices=json.loads(subprocess.check_output([sys.executable,"-m","runner.device_pool","--enumerate"],env=env))
    assert devices==json.loads(Path("env/device_mapping.json").read_bytes())["devices"]
    rows=scan(devices,samples=5,interval=.25)
    save(mode+".json",rows)
    selected=choose([r if r["pci_bus_id"]==os.environ["HLK_DEVICE_PCI"] else {**r,"samples":[]} for r in rows],min_free_bytes=8*2**30,max_busy=10)
    assert selected["runtime_index"]==7
    sys.exit()

with torch.inference_mode():
    device=verify_assigned_device()
    if mode=="correctness":
        from runner.weekly_op02 import load_contract
        rows,policy=load_contract("all")
        hist_path=Path('reports/evaluations/20261126_132531_779000_89347d/report.json')
        prior=json.loads(hist_path.read_bytes())
        assert sha(hist_path)=='7807507f066ef78417f7da4169d279d94f1e3346395a78bee7893f47fc902ff8'
        source=Path('kernels/hcu/reduce_sum_fp32.py')
        assert sha(source)==prior['source_hash']
        assert sha(TASK.directory/'reference.py')==prior['inputs']['generator_sha256']
        assert device['pci_bus_id']=='0000:9e:00.0'
        assert prior['plan'] and prior['plan']=={'block':256,'threads':128}
        assert policy['tolerance']==prior['tolerance_record']
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        kernel=build(128,4097,**prior['plan'])
        generated=base/'kernel_128_4097.hip'
        generated.write_text(kernel.get_kernel_source())
        assert sha(generated)==sha(hist_path.parent/'generated/kernel_128_4097.hip')
        checks=[]
        for spec in (c for c in rows if c['shape_id']=='R06'):
            row=prior['inputs']['cases'][spec['case_id']]
            assert all(row[k]==v for k,v in spec.items())
            inputs=saved_inputs(TASK,row)
            result=check_observed_call(TASK,{(128,4097):kernel},row,inputs,policy['tolerance'])
            checks.append({**spec,**result,'input_sha256':row['input_sha256'],'file_sha256':row['file_sha256']})
        assert {c['case_id'] for c in checks}=={'R06-uniform-s2026','R06-uniform-s2027','R06-tail-spike'}
        tail_row=prior['inputs']['cases']['R06-tail-spike']
        inputs=saved_inputs(TASK,tail_row)
        ref,fn=make_timed_calls(TASK,{(128,4097):kernel},tail_row,inputs,poison_output=True)
        expected=ref()
        actual=fn()
        tail=dict(case_id=tail_row['case_id'],shape=list(actual.shape),
                  reference_rows_equal_one=int(expected.eq(1).sum().item()),
                  candidate_rows_equal_one=int(actual.eq(1).sum().item()))
        passed=all(c['status']=='provisional_pass' for c in checks) and tail['shape']==[128,1] and tail['reference_rows_equal_one']==tail['candidate_rows_equal_one']==128
        gate=dict(device=device,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  timestamp=time.time(),historical_report=str(hist_path),historical_sha256=sha(hist_path),historical_pci=prior['device']['pci_bus_id'],
                  source=str(source),source_hash=sha(source),hip_sha256=sha(generated),reference_sha256=sha(TASK.directory/'reference.py'),
                  scope='B04 R06 correctness',plan=prior['plan'],tolerance=policy['tolerance'],cases=checks,tail_diagnostic=tail,passed=passed)
        with (base/'report.json').open('x') as f:json.dump(gate,f,indent=2)
        assert passed
        sys.exit()
    gate=json.loads((base/"report.json").read_bytes())
    assert device["pci_bus_id"]==gate["device"]["pci_bus_id"] and gate["passed"]
    hist=Path(gate["historical_report"])
    assert sha(hist)==gate["historical_sha256"] and sha(gate["source"])==gate["source_hash"]
    assert sha(TASK.directory/"reference.py")==gate["reference_sha256"]
    row=json.loads(hist.read_bytes())["inputs"]["cases"]["R06-uniform-s2026"]
    assert row["input_sha256"]==next(c["input_sha256"] for c in gate["cases"] if c["case_id"]==row["case_id"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    inputs=saved_inputs(TASK,row)
    kernel=build(128,4097,**gate["plan"])
    assert hashlib.sha256(kernel.get_kernel_source().encode()).hexdigest()==gate["hip_sha256"]
    kernels={(128,4097):kernel}
    check=check_observed_call(TASK,kernels,row,inputs,gate["tolerance"])
    assert check["status"]=="provisional_pass"
    reference,candidate=make_timed_calls(TASK,kernels,row,inputs)
    meta=dict(device=device,input_hash=row["input_sha256"],input_case=row["case_id"],plan=gate["plan"],
              source_hash=gate["source_hash"],generated_hash=gate["hip_sha256"],correctness=check,
              pid=os.getpid(),git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              time_unix=time.time(),worker_sha256=sha(__file__))
    if mode=="normal":
        result=benchmark_weekly_pair(reference,candidate)
        samples=result.pop("samples")
        with (out/"raw-timing.csv").open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(samples[0]))
            w.writeheader()
            w.writerows(samples)
        meta["timing"]=result
    else:
        for fn in (reference,candidate):
            for _ in range(20):fn()
        label="week3_OP02_R06_"+mode
        function={"candidate":candidate,"reference":reference}[mode]
        meta.update(range_label=label,trace_control="roctracer_start/stop with named range",
                    diagnostic_window=trace_calls(function,20,TraceControl(),label,synchronize=torch.cuda.synchronize))
    save(mode+"-worker.json",meta)
