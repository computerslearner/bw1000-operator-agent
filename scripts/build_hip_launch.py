"""Build the opt-in trusted HIP host binding against the active project Python and torch."""
import os
from pathlib import Path
import subprocess
import sysconfig
from tempfile import TemporaryDirectory

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    torch_root = Path(torch.__file__).resolve().parent
    dtk = Path("/opt/dtk")
    target = root/"runner"/("_hip_launch" + sysconfig.get_config_var("EXT_SUFFIX"))
    with TemporaryDirectory(dir=target.parent) as tmp:
        binary = Path(tmp)/target.name
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fPIC",
            "-shared", "-fvisibility=hidden", "-D__HIP_PLATFORM_AMD__", "-DUSE_ROCM",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-I"+sysconfig.get_path("include"), "-I"+str(torch_root/"include"),
            "-I"+str(dtk/"hip/include"), "-I"+str(dtk/"include"),
            str(root/"runner/native/hip_launch.cpp"), "-L"+str(torch_root/"lib"),
            "-L"+str(dtk/"hip/lib"), "-ltorch_python", "-lc10_hip", "-lc10", "-ltorch_cpu",
            "-lamdhip64", "-o", str(binary)], check=True)
        os.replace(binary,target)
    print(target)


if __name__ == "__main__":
    main()
