"""Launch one admitted HIP-Forge job inside an immutable /srv deployment.

After activating the project environment, run in repo/ with BASE and the
independently checked HIP_FORGE_MANIFEST_SHA256 exported:
python -B -m scripts.hip_forge_job calibration-7 7 roofline
python -B launcher/job.py --run-root /srv/... origin-7 7 forge --task ... --out ...
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def isolated(root, name, card, base):
    if card not in range(4, 8) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("bad job name or compute card")
    temp = root / "temp" / name
    if temp.resolve() != temp:
        raise ValueError("redirected temporary directory")
    temp.mkdir(parents=True, mode=0o700, exist_ok=False)
    env = dict(base, HIP_VISIBLE_DEVICES=str(card), PYTHONPATH=str(root / "repo"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HLK_FORBID_CTYPE_FALLBACK="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TILELANG_DISABLE_CACHE="1")
    for key in ("TMP", "TEMP", "TMPDIR", "TILELANG_TMP_DIR"):
        env[key] = str(temp)
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME",
                "HIP_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TORCH_HOME", "TVM_FFI_CACHE_DIR",
                "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "TILELANG_CACHE_DIR",
                "TRITON_CACHE_DIR"):
        path = temp / key.lower()
        path.mkdir()
        env[key] = str(path)
    return env


def command(tool, card, extra):
    modules = {"forge": "scripts.hip_forge", "roofline": "scripts.hip_forge_roofline",
               "safety": "scripts.hip_safe_baseline"}
    if card not in range(4, 8) or any(
            arg.startswith("--") and "--card".startswith(arg.split("=", 1)[0]) for arg in extra):
        raise ValueError("supply card only once")
    return [sys.executable, "-B", "-u", "-m", modules[tool], "--card", str(card), *extra]


def space(path):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize, s.f_favail


def safe(system, data):
    # Host reserves, not a model budget or a performance gate.
    return system[0] >= 3 << 30


def deployment_root(explicit, launcher):
    roots = [explicit.resolve()] if explicit else Path(launcher).resolve().parents
    for root in roots:
        if (root / "repo").is_dir() and (root / "deployment.json").is_file():
            return root
    raise ValueError("deployment not found, provide --run-root")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--run-root", type=Path)
    options, rest = parser.parse_known_args()
    name, index, tool, *extra = rest
    args = command(tool, int(index), extra)
    root = deployment_root(options.run_root, __file__)
    if not root.is_relative_to("/srv") or root.stat().st_dev == Path("/").stat().st_dev:
        raise ValueError("deployment must be on the /srv data volume")
    os.umask(0o077)
    env = isolated(root, name, int(index), os.environ)
    pause = root / "pause"
    with (Path(env["TMPDIR"]) / "disk.jsonl").open("x") as log:
        def sample():
            system, data = space("/"), space(root)
            print(json.dumps([time.time(), system, data]), file=log, flush=True)
            if not safe(system, data):
                pause.touch()
        sample()
        if pause.exists():
            raise SystemExit("dispatch paused, check disk log")
        # Do not interrupt a running worker or discard partial evidence.
        with subprocess.Popen(args, cwd=root / "repo", env=env) as job:
            while job.poll() is None:
                try:
                    job.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                sample()
            return job.returncode


if __name__ == "__main__":
    sys.exit(main())
