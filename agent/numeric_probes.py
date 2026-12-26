"""Run task-registered numerical witnesses against the compiled device package."""
import json, os

from optimization.device_worker import container, run_container
from runner.device_package import PACKAGES
from runner.observation import digest
from runner.process import save


def verify(work, package, binding, candidate, slot):
    command,bind=container(work,memory="4g")
    host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
    if host_mode:
        package_arg = str(package)
    else:
        bind(package,PACKAGES/package.name)
        package_arg = str(PACKAGES/package.name)
    log=run_container(work,command,["-m",binding["module"],"--package",package_arg],90,slot)
    lines=[line[len(binding["prefix"]):] for line in log.read_text().splitlines() if line.startswith(binding["prefix"])]
    if len(lines)!=1:
        raise ValueError("numeric probe returned no unique result")
    cases=json.loads(lines[0])
    if not isinstance(cases,dict) or not cases or any(not isinstance(v,dict) or type(v.get("passed")) is not bool for v in cases.values()):
        raise ValueError("invalid numerical witness result")
    if set(cases)!=set(binding["case_ids"]):
        raise ValueError("numeric probe omitted a registered contract witness")
    result={"candidate":candidate.id,"task_hash":candidate.manifest["task_hash"],"package_sha256":digest(package),
            "cases":cases,"passed":all(v["passed"] for v in cases.values())}
    save(work.parent/"semantic.json",result)
    if not result["passed"]:
        raise ValueError("numerical contract witness failed: "+",".join(k for k,v in cases.items() if not v["passed"]))
    return result
