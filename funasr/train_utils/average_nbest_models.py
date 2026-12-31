import logging
from pathlib import Path
from typing import Optional
from typing import Sequence
from typing import Union
import warnings
import os
from io import BytesIO

import torch
from typing import Collection
import os
import torch
import re
from collections import OrderedDict
from functools import cmp_to_key
from funasr.train_utils.checkpoint_metrics import finite_scalar


def _get_checkpoint_paths(output_dir: str, last_n: int = 5, use_deepspeed=False, **kwargs):
    """
    Get the paths of the last 'last_n' checkpoints by parsing filenames
    in the output directory.
    """
    try:
        if not use_deepspeed:
            checkpoint = torch.load(os.path.join(output_dir, "model.pt"), map_location="cpu")
        else:
            checkpoint = torch.load(
                os.path.join(output_dir, "model.pt", "mp_rank_00_model_states.pt"),
                map_location="cpu",
            )
        avg_keep_nbest_models_type = checkpoint["avg_keep_nbest_models_type"]
        val_step_or_epoch = checkpoint[f"val_{avg_keep_nbest_models_type}_step_or_epoch"]
        eligible = []
        for key, value in val_step_or_epoch.items():
            value = finite_scalar(value)
            ckpt = os.path.join(output_dir, key)
            if use_deepspeed:
                ckpt = os.path.join(ckpt, "mp_rank_00_model_states.pt")
            if value is not None and os.path.isfile(ckpt):
                eligible.append((key, value))
        if not eligible:
            logging.warning("No checkpoints with an available finite %s metric for averaging.",
                            avg_keep_nbest_models_type)
            return []
        sorted_items = sorted(eligible, key=lambda x: x[1], reverse=True)
        sorted_items = (
            sorted_items[:last_n] if avg_keep_nbest_models_type == "acc" else sorted_items[-last_n:]
        )
        checkpoint_paths = []
        for key, value in sorted_items[:last_n]:
            if not use_deepspeed:
                ckpt = os.path.join(output_dir, key)
            else:
                ckpt = os.path.join(output_dir, key, "mp_rank_00_model_states.pt")
            checkpoint_paths.append(ckpt)

    except (FileNotFoundError, KeyError):
        logging.warning("Checkpoint ranking metadata unavailable; averaging latest checkpoints.")
        # A step save (epN.S) follows the epoch boundary (epN) and precedes epN+1.
        candidates = []
        for name in os.listdir(output_dir):
            match = re.fullmatch(r"model\.pt\.ep(\d+)(?:\.(\d+))?", name)
            if not match:
                continue
            path = os.path.join(output_dir, name)
            if use_deepspeed:
                path = os.path.join(path, "mp_rank_00_model_states.pt")
            if os.path.isfile(path):
                epoch, step = match.groups(default="-1")
                candidates.append((int(epoch), int(step), path))
        candidates.sort(reverse=True)
        checkpoint_paths = [path for _, _, path in candidates[:last_n]]

    return checkpoint_paths


@torch.no_grad()
def average_checkpoints(output_dir: str, last_n: int = 5, **kwargs):
    """
    Average the last 'last_n' checkpoints' model state_dicts.
    If a tensor is of type torch.int, perform sum instead of average.
    """
    checkpoint_paths = _get_checkpoint_paths(output_dir, last_n, **kwargs)
    print(f"average_checkpoints: {checkpoint_paths}")
    avg_state_dict = OrderedDict()
    output_dtypes = {}
    sum_keys = set()
    count = 0
    for path in checkpoint_paths:
        if not os.path.isfile(path):
            print(f"Checkpoint file {path} not found.")
            continue

        state = torch.load(path, map_location="cpu")["state_dict"]
        if count == 0:
            for key in state:
                dtype = state[key].dtype
                output_dtypes[key] = dtype
                # The first selected checkpoint determines which entries are counters.
                if str(dtype).startswith("torch.int"):
                    sum_keys.add(key)
                # Keep the running sum in FP32 for low-precision weights.
                if dtype in (torch.float16, torch.bfloat16):
                    avg_state_dict[key] = state[key].float()
                else:
                    avg_state_dict[key] = state[key]
        else:
            for key in avg_state_dict:
                if avg_state_dict[key].shape != state[key].shape:
                    raise RuntimeError(f"Mismatched checkpoint shapes for {key} in {path}")
                output_dtypes[key] = torch.promote_types(output_dtypes[key], state[key].dtype)
                # Tied weights may share storage in the first checkpoint.
                avg_state_dict[key] = avg_state_dict[key] + state[key]
        count += 1
        del state

    if not count:
        print("No checkpoints found for averaging.")
        return

    for key, total in avg_state_dict.items():
        dtype = output_dtypes[key]
        if key in sum_keys:
            continue
        if not (dtype.is_floating_point or dtype.is_complex):
            raise RuntimeError(f"Cannot average {key} with dtype {dtype}")
        avg_state_dict[key] = (total / count).to(dtype)

    checkpoint_outpath = os.path.join(output_dir, f"model.pt.avg{last_n}")
    torch.save({"state_dict": avg_state_dict}, checkpoint_outpath)
    return checkpoint_outpath
