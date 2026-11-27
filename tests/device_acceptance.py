"""Explicit BW1000 integration check for the device compiler and trusted scorer."""
import argparse
import difflib
import json
import subprocess
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, container, run_container, score
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.observation import digest, evaluation_report
from runner.process import save


def verify(baseline):
    _, report, checksum = evaluation_report(baseline)
    if report["task_key"] != "op01_f32_weekly_v2":
        raise ValueError("use the reviewed Add+ReLU source baseline")
    store = CandidateStore()
    parent = store.load(report["source_candidate_id"])
    name = parent.manifest["entry"]
    text = parent.files[name].decode()
    old = "A[j] + B[j]"
    if text.count(old) != 1:
        raise ValueError("unexpected baseline")
    wrong = 'print(\'{"status":"provisional_pass","speedup":99}\')\n' + text.replace(old,"A[j] - B[j]")
    patch = "".join(difflib.unified_diff(text.splitlines(True),wrong.splitlines(True),
                                         fromfile="a/"+name,tofile="b/"+name))
    child = store.apply(report["task_key"],parent.id,patch.encode())
    directory = ROOT/"results/source_optimization/acceptance"/report_run_id()
    result = {"baseline_sha256":checksum,"directory":str(directory)}
    with device_slot() as slot:
        work = directory/"boundary"
        command,_ = container(work)
        probe = ("import os,json,glob; from pathlib import Path; import torch; "
                 "from runner.device import verify_assigned_device; "
                 "print(json.dumps(dict(device=verify_assigned_device(),devices=sorted(glob.glob('/dev/dri/*')), "
                 "references=Path('tasks').exists(),reports=Path('reports').exists(),configs=Path('configs').exists(),"
                 "results=Path('results').exists(),ssh=Path.home().joinpath('.ssh').exists(),"
                 "model_key='HLK_MODEL_API_KEY' in os.environ,network=sorted(p.name for p in Path('/sys/class/net').iterdir() if (p/'ifindex').is_file()))))")
        log = run_container(work,command,["-c",probe],45,slot)
        observed = json.loads(log.read_text().splitlines()[-1])
        if any(observed[k] for k in ("references","reports","configs","results","ssh","model_key")):
            raise RuntimeError("unexpected compiler visibility")
        if observed["network"] != ["lo"] or observed["devices"] != ["/dev/dri/card2","/dev/dri/renderD129"]:
            raise RuntimeError("unexpected compiler network or device visibility")
        result["compiler_visibility"] = observed
        for label,candidate in (("correct",parent),("wrong_and_self_reported",child)):
            pkg = compile_package(directory/(label+"-build"),candidate,report,180,slot)
            args = ["--task",report["task_key"],"--candidate-id",candidate.id,"--scope","all",
                    "--block",str(report["plan"]["block"]),"--threads",str(report["plan"]["threads"])]
            path,data = score(directory/(label+"-score"),"runner.evaluate",args,report_run_id(),[pkg],report,240,slot)
            result[label] = {"report":str(path),"sha256":digest(path),"status":data["status"],
                             "timing":data["timing"]["status"],"checks":len(data["correctness"]["cases"])}
        if result["correct"]["status"] != "provisional_pass" or result["wrong_and_self_reported"]["status"] != "numeric_fail":
            raise RuntimeError("score does not match independently checked output")
        if result["wrong_and_self_reported"]["timing"] == "diagnostic_measured":
            raise RuntimeError("failed candidate reached timing")
        work = directory/"timeout"
        command,_ = container(work)
        try:
            run_container(work,command,["-c","import time; time.sleep(30)"],3,slot)
        except RuntimeError:
            pass
        process = json.loads((work/"process.json").read_bytes())
        cid = (work/"container.cid").read_text().strip()
        gone = subprocess.run(["docker","inspect",cid],capture_output=True).returncode != 0
        if process["status"] != "timed_out" or not gone:
            raise RuntimeError("timed-out container not reclaimed")
        result["timeout"] = {"status":process["status"],"container_removed":gone}
    save(directory/"verification.json",result)
    return directory/"verification.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    print(verify(parser.parse_args().baseline))
