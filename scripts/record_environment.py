import hashlib, json, os, platform, subprocess, sys, time
from importlib.metadata import version
from pathlib import Path
import torch
import tilelang
root=Path(__file__).resolve().parents[1]
repo=root/'third_party/tilelang-hygon'
def run(args):
 return subprocess.check_output(args,text=True).strip()
wheel=root/'packages/torch-2.5.1+das.opt1.dtk25042-cp310-cp310-manylinux_2_28_x86_64.whl'
h=hashlib.sha256()
with wheel.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
r={'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'project_root':str(root),'host':platform.node(),'os':platform.platform(),'python':{'executable':sys.executable,'version':platform.python_version()},'dtk':{'path':str(Path('/opt/dtk').resolve()),'hipcc_version':run(['/opt/dtk/bin/hipcc','--version'])},'torch':{'distribution_version':version('torch'),'runtime_version':torch.__version__,'path':torch.__file__,'hip_version':torch.version.hip,'wheel_sha256':h.hexdigest()},'tilelang':{'version':tilelang.__version__,'path':tilelang.__file__,'git_commit':run(['git','-C',str(repo),'rev-parse','HEAD']),'git_status':run(['git','-C',str(repo),'status','--short']),'cmake_args':'-DUSE_CUDA=OFF -DUSE_ROCM=/opt/dtk -DUSE_HCU=ON; Release'},'device_mapping':json.loads((root/'env/device_mapping.json').read_text()),'visibility':{'HIP_VISIBLE_DEVICES':os.getenv('HIP_VISIBLE_DEVICES')},'local_compatibility':{'torch_c_dlpack_ext':version('torch-c-dlpack-ext'),'patch':'env/patches/torch-c-dlpack-ext-hip.patch','headers':'runtime/sysroot','note':'DLPack ROCm build loaded using rocm suffix; no system package installation'},'scope':'Project directory writes only; shared DTK and driver reused'}
(root/'env/environment.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(r,ensure_ascii=False,indent=2))
