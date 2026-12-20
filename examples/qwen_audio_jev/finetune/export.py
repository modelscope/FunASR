"""Merge a FunASR Jev checkpoint into its HF base and export a reloadable model."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from train import checkpoint_excludes, use_jev_source, verify_base_identity


def select_weights(run, weights):
    run = run.resolve()
    if weights is None:
        weights = run / "model.pt"
    elif weights.parent == Path("."):
        weights = run / weights
    weights = weights.expanduser().resolve()
    if weights.parent != run:
        raise ValueError("Choose a checkpoint directly inside the selected run")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return weights


def cpu_training_heads(model_conf):
    if model_conf.get("training_device") != "cpu":
        return ()
    heads = model_conf.get("active_heads", [])
    if model_conf.trainable != "heads" or not heads or set(heads) - {"choice", "noul", "score"}:
        raise ValueError("Invalid CPU head-only training config")
    return heads


def checked_state(current, state, mode, objective="sft", cpu_heads=()):
    if objective == "rlcd":
        import torch

        step = state.get("rlcd_step")
        if not isinstance(step, torch.Tensor) or step.dtype != torch.long or step.shape != () or step.item() < 0:
            raise ValueError("Invalid RLCD sampler state")
        state = {key: value for key, value in state.items() if key != "rlcd_step"}
    excluded = tuple(checkpoint_excludes(mode))
    expected = {"jev." + key for key in current if not ("jev." + key).startswith(excluded)}
    if expected != state.keys():
        missing = sorted(expected - state.keys())[:4]
        extra = sorted(state.keys() - expected)[:4]
        raise ValueError(f"Checkpoint keys disagree with the training config: missing={missing}, extra={extra}")
    result = {}
    for key, value in state.items():
        name = key.removeprefix("jev.")
        original = current[name]
        if cpu_heads:
            import torch

            if value.dtype != torch.float32:
                raise ValueError(f"CPU checkpoint tensor {name} has incompatible dtype")
            if name.split(".")[1] not in cpu_heads and not torch.equal(value, original.float()):
                raise ValueError("Checkpoint changes an inactive decision head: " + name)
            value = value.to(original.dtype)
        if original.shape != value.shape or original.dtype != value.dtype:
            raise ValueError(f"Checkpoint tensor {name} has incompatible shape or dtype")
        result[name] = value
    return result


def copy_checkpoint_assets(checkpoint, output):
    """Carry the tokenizer, frontend and optional Hub runtime modules into a full export."""
    for pattern in (
        "LICENSE*", "THIRD_PARTY_NOTICES*",
        "tokenizer*", "vocab*", "merges.txt", "added_tokens.json", "special_tokens_map.json",
        "mel_filters.npz", "preprocessor_config.json", "processor_config.json",
        "chat_template.jinja", "configuration_jev.py", "modeling_jev.py",
        "processing_jev.py", "tokenization_jev.py", "audio_jev.py", "streaming_jev.py",
        "feature_extraction_jev.py", "pipeline_jev.py", "modeling_jev_decision.py",
    ):
        for item in checkpoint.glob(pattern):
            if item.is_file():
                shutil.copy2(item, output / item.name)


def write_full_export(base, stage, config, state):
    import torch
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint

    cpu_heads = cpu_training_heads(config.model_conf)
    model = JevForAudioDecision.from_pretrained(
        base, dtype="auto" if cpu_heads else torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.load_state_dict(checked_state(model.state_dict(), state, config.model_conf.trainable,
                                        config.model_conf.get("objective", "sft"), cpu_heads),
                          strict=False)
    model.eval().save_pretrained(stage, max_shard_size="2GB", safe_serialization=True)
    copy_checkpoint_assets(base, stage)
    inspect_hf_checkpoint(stage)


def write_head_export(base, stage, config, state, pin):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qwen_audio_jev.hf_runner import digest_file
    try:
        from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
    except ImportError as error:
        raise ValueError("Use --jev-source with the SDK 0.3.0 source or newer for --decision-head") from error

    heads = config.model_conf.get("active_heads", [])
    if config.model_conf.trainable != "heads" or len(heads) != 1 or heads[0] not in ("choice", "noul", "score"):
        raise ValueError("Compact export requires a single active task trained with --trainable heads")
    task = heads[0]
    index = base / "model.safetensors.index.json"
    mapping = json.loads(index.read_bytes())["weight_map"] if index.exists() else None
    original = {}
    for name in ("choice", "noul", "score"):
        for suffix in ("weight", "bias"):
            key = f"jev_decision_head.{name}.{suffix}"
            shard = mapping[key] if mapping is not None else "model.safetensors"
            with safe_open(base / shard, framework="pt", device="cpu") as archive:
                original[key] = archive.get_tensor(key)
    updated = checked_state(original, state, "heads", config.model_conf.get("objective", "sft"),
                            cpu_training_heads(config.model_conf))
    prefix = f"jev_decision_head.{task}."
    for key, value in updated.items():
        if not key.startswith(prefix) and not torch.equal(value.view(torch.uint8), original[key].view(torch.uint8)):
            raise ValueError("Checkpoint changes an inactive decision head: " + key)
    stage.mkdir()
    weights = stage / (task + ".safetensors")
    save_file({k: v.contiguous() for k, v in updated.items() if k.startswith(prefix)}, weights)
    descriptor = stage / "decision-head.json"
    descriptor.write_text(json.dumps({"task": task, "weights": weights.name, "sha256": digest_file(weights),
                                      "base_receipt_sha256": pin}, indent=2) + "\n", encoding="utf-8")
    verified_tensors(base, read_descriptor(descriptor))


def export(run, output, weights, *, decision_head=False, base_receipt_sha256=None, jev_source=None):
    import torch
    from omegaconf import OmegaConf

    config = OmegaConf.load(run / "config.yaml")
    if config.model != "JevFinetune":
        raise ValueError("Expected a JevFinetune run")
    use_jev_source(jev_source or Path(config.model_conf.jev_source))
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint

    base = Path(config.model_conf.jev_checkpoint).resolve()
    output = output.expanduser().resolve()
    if output.exists() or output == base or base in output.parents:
        raise ValueError("Choose a new export directory outside the base checkpoint")
    if base_receipt_sha256 is not None and not decision_head:
        raise ValueError("--base-receipt-sha256 requires --decision-head")
    pin = config.get("base_receipt_sha256")
    if decision_head:
        if not config.get("base_stat_sha256"):
            raise ValueError("Compact export requires the original training base fingerprint")
        if base_receipt_sha256 is not None and pin is not None and pin != base_receipt_sha256:
            raise ValueError("Explicit base receipt conflicts with the training config")
        pin = pin or base_receipt_sha256
        if not pin:
            raise ValueError("This run lacks a saved base receipt SHA-256. Supply --base-receipt-sha256 "
                             "from the independently recorded original training base.")
    source = select_weights(run, weights)
    verify_base_identity(config, inspect_hf_checkpoint(base)["stat_sha256"])
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".jev-export-") as temporary:
        stage = Path(temporary) / "model"
        if decision_head:
            write_head_export(base, stage, config, state, pin)
        else:
            write_full_export(base, stage, config, state)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path, help="Checkpoint inside RUN, e.g. model.pt.best (default: model.pt)")
    parser.add_argument("--decision-head", action="store_true", help="Export the single trained head for SDK 0.3.0+")
    parser.add_argument("--base-receipt-sha256", help="Original training-base receipt SHA-256 for an older head run")
    parser.add_argument("--jev-source", type=Path, help="Jev SDK checkout (default: training config)")
    args = parser.parse_args()
    export(args.run, args.output, args.weights, decision_head=args.decision_head,
           base_receipt_sha256=args.base_receipt_sha256, jev_source=args.jev_source)


if __name__ == "__main__":
    main()
