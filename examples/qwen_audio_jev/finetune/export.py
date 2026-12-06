"""Merge a FunASR Jev checkpoint into its HF base and export a reloadable model."""
import argparse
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


def checked_state(current, state, mode, objective="sft"):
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
        if original.shape != value.shape or original.dtype != value.dtype:
            raise ValueError(f"Checkpoint tensor {name} has incompatible shape or dtype")
        result[name] = value
    return result


def export(run, output, weights):
    import torch
    from omegaconf import OmegaConf

    config = OmegaConf.load(run / "config.yaml")
    if config.model != "JevFinetune":
        raise ValueError("Expected a JevFinetune run")
    use_jev_source(Path(config.model_conf.jev_source))
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint

    base = Path(config.model_conf.jev_checkpoint).resolve()
    output = output.expanduser().resolve()
    if output.exists() or base in output.parents:
        raise ValueError("Choose a new export directory outside the base checkpoint")
    source = select_weights(run, weights)
    verify_base_identity(config, inspect_hf_checkpoint(base)["stat_sha256"])
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    model = JevForAudioDecision.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.load_state_dict(checked_state(model.state_dict(), state, config.model_conf.trainable,
                                        config.model_conf.get("objective", "sft")),
                          strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".jev-export-") as temporary:
        stage = Path(temporary) / "model"
        model.eval().save_pretrained(stage, max_shard_size="2GB", safe_serialization=True)
        for pattern in (
            "LICENSE*", "THIRD_PARTY_NOTICES*",
            "tokenizer*", "vocab*", "merges.txt", "added_tokens.json", "special_tokens_map.json",
            "mel_filters.npz", "preprocessor_config.json", "processor_config.json",
            "chat_template.jinja", "configuration_jev.py", "modeling_jev.py",
            "processing_jev.py", "tokenization_jev.py", "audio_jev.py", "streaming_jev.py",
        ):
            for item in base.glob(pattern):
                if item.is_file():
                    shutil.copy2(item, stage / item.name)
        inspect_hf_checkpoint(stage)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path, help="Checkpoint inside RUN, e.g. model.pt.best (default: model.pt)")
    args = parser.parse_args()
    export(args.run, args.output, args.weights)


if __name__ == "__main__":
    main()
