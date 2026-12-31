"""Container-backed correctness checks for reviewed HCU source candidates."""
import json
import os
import re
import subprocess
from pathlib import Path

from optimization.jobs import device_slot
from runner.contract import ROOT, evaluation_task, report_run_id
from runner.observation import digest
from runner.process import run_command, save

DEFAULT_IMAGE = "sha256:1d458166e8ae521516dd9a025f100685cf5d2809eeb419539a11d8b66f340242"


def scoring_image(environ=None):
    image = (os.environ if environ is None else environ).get("HLK_SCORING_IMAGE", DEFAULT_IMAGE)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("HLK_SCORING_IMAGE must be an immutable Docker image ID")
    return image


IMAGE = scoring_image()


def bind_runtime(bind, names):
    """Preserve absolute editable-install and venv paths in isolated checkouts."""
    for name in names:
        path = ROOT / name
        resolved = path.resolve()
        bind(resolved, path)
        if resolved != path:
            bind(resolved, resolved)


def selected_devices():
    from runner.device import assigned_pci_bus_id
    drm=Path("/sys/bus/pci/devices")/assigned_pci_bus_id()/"drm"
    cards=sorted(p.name for p in drm.glob("card[0-9]*"))
    renders=sorted(p.name for p in drm.glob("renderD[0-9]*"))
    if len(cards)!=1 or len(renders)!=1:
        raise ValueError("assigned PCI device does not have one card and render node")
    return ("/dev/kfd","/dev/dri/"+renders[0],"/dev/dri/"+cards[0])


def __getattr__(name):
    # Older callers import DEVICES explicitly. Resolve the binding only on
    # demand, as container_base does, so offline imports never probe sysfs.
    if name == "DEVICES":
        return selected_devices()
    raise AttributeError(name)


ENTRYPOINT = """set -e
source env/activate.sh
export HIP_VISIBLE_DEVICES=0
export TMPDIR=/jit XDG_CACHE_HOME=/tmp/xdg TORCH_EXTENSIONS_DIR=/tmp/torch
export TILELANG_CACHE_DIR=/tmp/tilelang TILELANG_TMP_DIR=/jit/tilelang TVM_FFI_CACHE_DIR=/tmp/tvm
export PYTHONPATH="$HLK_ROOT/third_party/tilelang-hygon:$HLK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TILELANG_TMP_DIR"
exec "$HLK_ROOT/.venv/bin/python" -m runner.evaluate "$@"
"""


def container_base(work, *, memory="2g"):
    uid, gid = os.getuid(), os.getgid()
    if uid == 0:
        raise RuntimeError("start the HCU check from the project account")
    cidfile = work / "container.cid"
    passwd = work / "passwd"
    passwd.write_text(f"root:x:0:0:root:/root:/bin/sh\n"
                      f"hcu-worker:x:{uid}:{gid}:HCU worker:/tmp:/bin/bash\n")
    command = ["docker", "run", "--rm", "--pull=never", "--network=none",
               "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--pids-limit=128", f"--memory={memory}", "--cpus=2", "--user", f"{uid}:{gid}",
               "--cidfile", str(cidfile), "--workdir", str(ROOT),
               "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,mode=1777,size=128m",
               "--tmpfs", "/jit:rw,exec,nosuid,nodev,mode=1777,size=512m",
               "--tmpfs", f"/var/log/hylog:rw,noexec,nosuid,nodev,uid={uid},gid={gid},mode=1777,size=16m"]
    # Some locally cached host-mounted runtime images intentionally omit
    # /sbin/docker-init.  Keep the hardened default when the image provides
    # it, while allowing a validated image to opt out without changing the
    # scoring contract or the project mounts.
    if os.environ.get("HLK_CONTAINER_INIT", "1") != "0":
        command.insert(3, "--init")
    for name, value in {"HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1",
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
        command.extend(("--env", f"{name}={value}"))
    for name in ("HLK_DEVICE_PCI", "HLK_DEVICE_INDEX"):
        if name in os.environ:
            command.extend(("--env", f"{name}={os.environ[name]}"))
    for device in selected_devices():
        command.extend(("--device", f"{device}:{device}:rw"))

    def bind(source, target, *, readonly=True):
        command.extend(("--mount", f"type=bind,source={source},target={target}"
                        + (",readonly" if readonly else "")))

    # Editable TileLang installations keep absolute source paths in their
    # finder metadata.  An overlay checkout therefore needs an alias mount at
    # each recorded ``third_party`` path, otherwise the container imports a
    # path that exists only on the host checkout and fails before compilation.
    venv = (ROOT / ".venv").resolve()
    editable_targets = set()
    for metadata in venv.glob("lib/python*/site-packages/*editable*.pth"):
        try:
            lines = metadata.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            target = Path(line.strip())
            if (target.is_absolute() and target.name == "third_party"
                    and target != ROOT / "third_party" and target not in editable_targets):
                bind(ROOT / "third_party", target)
                editable_targets.add(target)

    for path in map(Path, ("/usr", "/lib64", "/lib/x86_64-linux-gnu", "/opt/dtk", "/opt/hyhal")):
        bind(path.resolve(), path)
    bind(passwd, "/etc/passwd")
    return command, bind


def container_command(work, candidate, spec, run_id, plan):
    command, bind = container_base(work)
    bind_runtime(bind, ("runner", "tasks", "kernels", "optimization", "env", "schemas", "runtime", ".venv",
                        "third_party"))
    if not spec.is_relative_to(ROOT / "tasks"):
        bind(spec, spec)
    bind(candidate.directory, candidate.directory)
    bind(work / "evaluations", ROOT / "reports/evaluations", readonly=False)
    bind(work / "inputs", ROOT / "results/inputs", readonly=False)

    return [*command, "--entrypoint", "/bin/bash", IMAGE, "-c", ENTRYPOINT, "hcu-check",
            "--task", candidate.manifest["task_key"], "--candidate-id", candidate.id, "--scope", "all",
            "--block", str(plan["block"]), "--threads", str(plan["threads"]), "--run-id", run_id, "--check-only"]


def check_candidate(directory, candidate, plan):
    task_key = candidate.manifest["task_key"]
    _, policy, _, _ = evaluation_task(task_key, "all")
    spec = (ROOT / policy["spec_path"]).resolve()
    if not spec.is_relative_to(ROOT) or not spec.is_file():
        raise ValueError("missing project task specification")
    run_id = report_run_id()
    work = directory / "isolated_checks" / run_id
    with device_slot() as slot_fd:
        for name in ("evaluations", "inputs"):
            (work / name).mkdir(parents=True)
        host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
        if host_mode:
            # Explicit development fallback for servers without a usable
            # scoring image. Candidate registration, task contract checks and
            # the evaluator's full correctness gate remain unchanged.
            command = [os.environ.get("PYTHON", "python"), "-m", "runner.evaluate",
                       "--task", task_key, "--candidate-id", candidate.id,
                       "--scope", "all", "--block", str(plan["block"]),
                       "--threads", str(plan["threads"]), "--run-id", run_id,
                       "--check-only"]
        else:
            command = container_command(work, candidate, spec, run_id, plan)
        cidfile = work / "container.cid"
        try:
            process = run_command(command, work / "container.log", timeout_seconds=240,
                                  output_limit_bytes=8 * 1024 * 1024, pass_fds=(slot_fd,))
            save(work / "process.json", process)
        finally:
            if cidfile.exists():
                container_id = cidfile.read_text().strip()
                if container_id:
                    subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=15)
        path = work / "evaluations" / run_id / "report.json"
        if host_mode:
            global_path = ROOT / "reports/evaluations" / run_id / "report.json"
            if global_path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(global_path.read_bytes())
        if not path.is_file():
            raise RuntimeError(f"isolated HCU check produced no report, see {work / 'container.log'}")
        report = json.loads(path.read_bytes())
        if (report.get("run_id") != run_id or report.get("task_key") != task_key
                or report.get("source_candidate_id") != candidate.id
                or report.get("source_manifest_sha256") != candidate.manifest_sha256
                or report.get("plan") != plan):
            raise ValueError("isolated HCU report differs from the reviewed source and plan")
        result = {"status": report["status"], "run_id": run_id, "image": IMAGE,
                  "candidate_id": candidate.id, "device": report.get("device"),
                  "report": str(path), "report_sha256": digest(path)}
        save(work / "check.json", result)
        return result
