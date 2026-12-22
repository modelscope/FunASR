# Copyright FunASR (https://github.com/modelscope/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

"""Device helpers for Fun-ASR-Nano runtime paths."""

import os

_SUPPORTED_AUTOCAST_DEVICE_TYPES = {"cuda", "xpu", "mps", "npu"}
_VLLM_MULTIPROC_METHOD_ENV = "VLLM_WORKER_MULTIPROC_METHOD"


def _device_type_from_value(device):
    """Resolve a device type without requiring optional backend registration."""
    if device is None:
        return "cpu"

    device_type = getattr(device, "type", None)
    if device_type:
        return str(device_type).lower()

    if isinstance(device, str):
        return device.split(":", 1)[0].lower()

    return str(device).split(":", 1)[0].lower()


def resolve_autocast_device_type(device):
    """Return the torch.autocast device_type for a Fun-ASR-Nano device.

    PyTorch builds without torch_npu may reject ``torch.device("npu:0")`` before
    torch_npu registers the backend. Parse strings directly so NPU requests do
    not fall back to CPU autocast, which only supports bf16 and caused #3034.
    """
    device_type = _device_type_from_value(device)
    if device_type in _SUPPORTED_AUTOCAST_DEVICE_TYPES:
        return device_type
    return "cpu"


def configure_vllm_multiprocess_method(device, env=None):
    """Default vLLM worker multiprocessing to ``spawn`` on Ascend NPU.

    On Ascend NPU, ``vllm-ascend`` initializes the NPU runtime in the parent
    process before vLLM launches the V1 ``EngineCore`` subprocess. Using the
    default ``fork`` start method fails with ``Cannot re-initialize NPU in
    forked subprocess``. Setting ``VLLM_WORKER_MULTIPROC_METHOD=spawn`` before
    importing/initializing vLLM avoids that crash while preserving any explicit
    caller override. Callers running from Python scripts must guard their
    entrypoint with ``if __name__ == "__main__":``.

    Args:
        device: Target device string or device-like object.
        env: Optional mapping to update (defaults to ``os.environ``).

    Returns:
        ``"spawn"`` if the env var was set, otherwise ``None``.
    """
    if _device_type_from_value(device) != "npu":
        return None
    target_env = os.environ if env is None else env
    if not target_env.get(_VLLM_MULTIPROC_METHOD_ENV):
        target_env[_VLLM_MULTIPROC_METHOD_ENV] = "spawn"
        return "spawn"
    return None
