"""Memory lower bound for the single-device BF16 Base/all AdamW recipe."""
import json
from math import prod
from pathlib import Path
import re


_PACKED_EXPERT = re.compile(r"language_model\.model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)")


def expert_training_bytes(checkpoint):
    root = Path(checkpoint)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = {file for name, file in weight_map.items() if _PACKED_EXPERT.fullmatch(name)}
    else:
        weight_map = None
        shards = {"model.safetensors"}
    parameters = 0
    for file in shards:
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Invalid Jev shard filename {file!r}")
        with (root / file).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 16 * 1024**2:
                raise ValueError(f"Invalid Jev safetensors header in {file}")
            header = json.loads(stream.read(size))
        for name, entry in header.items():
            if _PACKED_EXPERT.fullmatch(name) and entry["dtype"] == "BF16":
                if weight_map is None or weight_map.get(name) == file:
                    parameters += prod(entry["shape"])
    # The model stacks all routed experts in each layer's dense Parameters.
    # AdamW keeps equally shaped first/second moments beside weights and grads.
    return parameters * 2 * 4


def _gpu_total_memory():
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return None


def check_base_all_capacity(checkpoint, variant, trainable):
    if trainable != "all" or variant not in ("base", "qwen-audio-3.1-jev"):
        return
    capacity = _gpu_total_memory()
    if capacity is None:
        return
    required = expert_training_bytes(checkpoint)
    if required > capacity:
        raise ValueError(
            f"Base/all requires at least {required / 1024**3:.2f} GiB for the packed routed experts "
            f"alone (BF16 weights, gradients and AdamW moments). This GPU has {capacity / 1024**3:.2f} "
            "GiB total. The other layers and activations also require memory."
        )
