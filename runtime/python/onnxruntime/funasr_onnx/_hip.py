"""Optional Linux ROCm hip-ep integration for the standalone ONNX wrappers."""

import ctypes
import os
from pathlib import Path
from threading import Lock

import onnxruntime as ort


_PROVIDER = "AMDGPUExecutionProvider"
_registration_lock = Lock()


def _hip_pci_id(library):
    # The direct HIP profile uses the default HIP device. ORT's PCI inventory
    # can include GPUs outside the process's HIP visibility mask.
    hip = ctypes.CDLL(str(library))
    count = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(count)) or count.value != 1:
        raise RuntimeError("HIP inference requires exactly one visible GPU (HIP_VISIBLE_DEVICES)")
    pci = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(pci, len(pci), 0) or not pci.value:
        raise RuntimeError("Could not identify HIP device 0")
    return pci.value.decode().lower()


def create_hip_session(model_file, options):
    library = Path(os.environ.get("FUNASR_HIP_EP", ""))
    if not library.is_absolute() or library.name != "libhipgpu.so" or not library.is_file():
        raise ValueError("Set FUNASR_HIP_EP to the absolute path of hip-ep's libhipgpu.so")
    if not hasattr(ort.InferenceSession, "get_provider_graph_assignment_info"):
        raise RuntimeError("HIP requires ONNX Runtime with plugin graph assignment support")

    pci = _hip_pci_id(library)
    # Registration is process-wide, including across encoder/decoder sessions.
    with _registration_lock:
        if _PROVIDER not in ort.get_available_providers():
            ort.register_execution_provider_library(_PROVIDER, str(library))
        devices = [d for d in ort.get_ep_devices() if d.ep_name == _PROVIDER]

    for device in devices:
        if device.device.metadata.get("pci_bus_id", "").lower() == pci:
            if not library.samefile(device.ep_metadata["library_path"]):
                raise RuntimeError(f"{_PROVIDER} is registered with a different library")
            break
    else:
        raise RuntimeError(f"ONNX Runtime did not expose {_PROVIDER} for HIP device {pci}")

    options.add_provider_for_devices([device], {"profile": "hip"})
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    session = ort.InferenceSession(model_file, sess_options=options, enable_fallback=False)
    assigned = {p.ep_name for p in session.get_provider_graph_assignment_info() if p.get_nodes()}
    if assigned != {_PROVIDER}:
        raise RuntimeError(f"Expected graph assignment to {_PROVIDER} only, got {assigned}")
    return session
