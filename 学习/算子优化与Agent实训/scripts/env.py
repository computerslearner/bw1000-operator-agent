"""python scripts/env.py：只读检查，不安装或修改公共配置。"""
import importlib.util
import json
import platform
import shutil
import sys

report = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
              nvcc=shutil.which('nvcc'), ninja=shutil.which('ninja'))
if importlib.util.find_spec('torch'):
    import torch
    report.update(torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
                  gpu_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        report['device'] = torch.cuda.get_device_name()
print(json.dumps(report, ensure_ascii=False, indent=2))
