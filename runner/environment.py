"""Minimal worker environment and read-only device monitoring."""
import json
import os
import subprocess
import time

from runner.device import assigned_pci_bus_id
from pathlib import Path
from runner.contract import ROOT


def child_environment():
    names = ("PATH HOME LANG LC_ALL TZ LD_LIBRARY_PATH LIBRARY_PATH C_INCLUDE_PATH "
             "CPLUS_INCLUDE_PATH ROCM_PATH HIP_PATH DTKROOT HYHAL_PATH AMDGPU_TARGETS "
             "MIOPEN_FIND_MODE VIRTUAL_ENV HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HLK_DEVICE_PCI HLK_DEVICE_INDEX "
             "CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HLK_PREPARED_LAUNCH_BINDING HLK_MATRIX_FP16_LIBRARY HLK_MATRIX_FP16_FLAGS HLK_MATRIX_FUSED_FP16_LIBRARY HLK_ELEMENTWISE_REDUCE_LIBRARY HLK_SMALL_MATMUL_LIBRARY HLK_ELEMENTWISE_LIBRARY TMPDIR XDG_CACHE_HOME "
             "TORCH_EXTENSIONS_DIR TILELANG_CACHE_DIR TILELANG_TMP_DIR TVM_FFI_CACHE_DIR "
             "HLK_SCORING_IMAGE HLK_ISOLATION_MODE HLK_CONTAINER_INIT HLK_FORBID_CTYPE_FALLBACK").split()
    env = {name: os.environ[name] for name in names if name in os.environ}
    env.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1", TILELANG_DISABLE_CACHE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def device_snapshot():
    try:
        if os.environ.get("HLK_DEVICE_PCI"):
            return {"status":"recorded", **pci_load_window(assigned_pci_bus_id(), samples=1),
                    "meaning":"instantaneous PCI sample; no exclusive access claim"}
        mapping = json.loads((ROOT / "env/device_mapping.json").read_text())
        index = str(mapping["assigned_runtime_index"])
        result = subprocess.run(
            ["/opt/hyhal/bin/hy-smi", "-d", index, "--showuse", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5, check=True)
        return {"status": "recorded", "pci_bus_id": mapping["assigned_pci_bus_id"], "data": json.loads(result.stdout),
                "meaning": "instantaneous sample; not proof of exclusive access"}
    except Exception as exc:
        return {"status": "not_available", "reason": repr(exc)}

def pci_load_window(pci_bus_id, *, samples=3, interval=0.2):
    """Sample the assigned physical device outside timed groups."""
    if pci_bus_id.lower() != assigned_pci_bus_id():
        raise ValueError("load window requires the assigned BW1000 PCI address")
    directory = Path("/sys/bus/pci/devices") / pci_bus_id
    fields = {"gpu_busy_percent":"gpu_busy_percent","mem_busy_percent":"mem_busy_percent",
              "vram_used_bytes":"mem_info_vram_used","vram_total_bytes":"mem_info_vram_total"}
    rows = []
    for i in range(samples):
        row = {"unix_time":time.time()}
        for key,filename in fields.items():
            try:
                row[key] = int((directory/filename).read_text().strip())
            except (ValueError,OSError):
                row[key] = None
        rows.append(row)
        if i+1 < samples:
            time.sleep(interval)
    return {"pci_bus_id":pci_bus_id,"samples":rows,"source":"host_pci_sysfs"}
