"""Verify the assigned PCI identity before running candidate code."""
import ctypes
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

def assigned_pci_bus_id():
    data = json.loads((ROOT / "env/device_mapping.json").read_text())
    pci, index = os.environ.get("HLK_DEVICE_PCI"), os.environ.get("HLK_DEVICE_INDEX")
    if pci is not None or index is not None:
        if not any(str(row["runtime_index"]) == index and row["pci_bus_id"].lower() == (pci or "").lower()
                   for row in data.get("devices", [])):
            raise ValueError("run-level device binding differs from the registered HIP/PCI pair")
        return pci.lower()
    return data["assigned_pci_bus_id"].lower()


def verify_assigned_device():
    lib = ctypes.CDLL("/opt/dtk/hip/lib/libamdhip64.so")
    lib.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    bus = ctypes.create_string_buffer(64)
    if lib.hipDeviceGetPCIBusId(bus, 64, 0) != 0:
        raise RuntimeError("cannot query HIP device PCI identity")
    expected = assigned_pci_bus_id()
    if bus.value.decode().lower() != expected or torch.cuda.device_count() != 1:
        raise RuntimeError("activate the verified single-card environment before running")
    return {"logical_device": 0, "pci_bus_id": bus.value.decode(), "assigned_pci_bus_id": expected,
            "name": torch.cuda.get_device_name(0)}
