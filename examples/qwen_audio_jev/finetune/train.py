"""Fine-tune Jev with the same training entry point as funasr-train-ds."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import warnings

from dataset import JevDataset, load_manifests, validate_manifests


def use_jev_source(source, *, for_training=False):
    source = source.expanduser().resolve()
    package = source / "src" / "qwen_audio_jev"
    if not (package / "hf" / "modeling_jev.py").is_file() or not (package / "protocol.py").is_file():
        raise ValueError(f"Missing Jev HF model or request protocol in {source}")
    if for_training and not all((package / name).is_file() for name in ("data.py", "training.py")):
        raise ValueError(f"Jev source at {source} lacks the training helpers. "
                         "Use the Qwen-Audio-Jev revision in the fine-tuning README.")
    sys.path.insert(0, str(package.parent))
    import qwen_audio_jev.protocol

    if Path(qwen_audio_jev.protocol.__file__).resolve().parent != package:
        raise RuntimeError("A different qwen_audio_jev was already imported")
    return source


def checkpoint_excludes(mode):
    if mode == "all":
        return []
    excluded = ["jev.language_model.", "jev.audio_encoder."]
    if mode == "heads":
        excluded.append("jev.audio_adaptor.")
    return excluded


def device_model_conf(device, variant, trainable):
    if device == "cpu":
        from qwen_audio_jev.variants import JEV_TINY

        if variant != JEV_TINY or trainable != "heads":
            raise ValueError("--device cpu supports Tiny with --trainable heads")
        return {"training_device": "cpu"}
    # Preserve the model_conf stored by existing BF16 GPU runs for --resume.
    return {}


def verify_base_identity(config, actual):
    expected = config.get("base_stat_sha256")
    if expected is None:
        warnings.warn("This legacy run has no base checkpoint fingerprint. Verify the original "
                      "immutable checkpoint revision before reusing its saved weights.", stacklevel=2)
    elif expected != actual:
        raise ValueError("The base checkpoint files changed since training; restore its original revision")


def record_base_receipt(config, base, previous=None):
    """Bind new single-head runs to the verified export used from their first epoch."""
    from qwen_audio_jev.hf_runner import digest_file, verify_export_receipt

    if previous is not None and "base_receipt_sha256" not in previous:
        return
    receipt = base / "HF_EXPORT_COMPLETE.json"
    if not receipt.is_file():
        if previous is not None:
            raise ValueError("Training base receipt is missing on resume")
        return
    pin = digest_file(receipt)
    if previous is not None and previous["base_receipt_sha256"] != pin:
        raise ValueError("Training base receipt changed on resume")
    if not verify_export_receipt(base) or digest_file(receipt) != pin:
        raise ValueError("Training base receipt changed during verification")
    config["base_receipt_sha256"] = pin


def check_inputs(datasets, processor):
    from model import pack_request

    report = {}
    for split, (path, rows) in datasets.items():
        max_tokens = 0
        decision_count = 0
        for row in rows:
            request = row["request"]
            try:
                packed = pack_request(processor, request)
                decisions = len(packed["decision_positions"]) if request.get("streaming") else 1
                if request.get("streaming") and decisions != len(row["target"]):
                    raise ValueError(
                        f"Decoded window count {decisions} differs from target count {len(row['target'])}"
                    )
            except (ValueError, OSError, RuntimeError, EOFError) as error:
                files = ", ".join(f"audio_{i}={file}" for i, file in enumerate(request["audio"]))
                raise ValueError(f"{path}: {split} example {row['id']!r} ({files}): {error}") from error
            decision_count += decisions
            max_tokens = max(max_tokens, packed["input_ids"].shape[-1])
        report[split] = {"records": len(rows), "decisions": decision_count, "max_tokens": max_tokens}
    return report


def train(args):
    source = use_jev_source(args.jev_source, for_training=True)
    from qwen_audio_jev.hf_runner import digest_file, inspect_hf_checkpoint

    train_path, valid_path = args.train.resolve(), args.validation.resolve()
    checkpoint = args.checkpoint.expanduser().resolve(strict=True) if args.checkpoint else None
    base_info = inspect_hf_checkpoint(checkpoint) if checkpoint else {}
    manifest_options = dict(variant=base_info.get("variant"), trainable=args.trainable)
    if args.check_inputs:
        if checkpoint is None:
            raise ValueError("--check-inputs requires --checkpoint for its tokenizer and mel filters")
        training, validation, heads = load_manifests(train_path, valid_path, **manifest_options)
        from model import load_processor

        processor = load_processor(checkpoint, source, args.seq_length)
        splits = check_inputs({"train": (train_path, training), "validation": (valid_path, validation)},
                              processor)
        print(json.dumps({"status": "INPUTS_CHECKED", "active_heads": heads, "splits": splits}))
        return
    heads = validate_manifests(train_path, valid_path, **manifest_options)
    if args.validate_only:
        print(json.dumps({"status": "VALID", "active_heads": heads}))
        return
    if args.checkpoint is None or args.output is None:
        raise ValueError("--checkpoint and --output are required for training")
    if args.epochs < 1 or not 0 < args.learning_rate < 1:
        raise ValueError("Use a positive epoch count and a learning rate between 0 and 1")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("This recipe runs in a single process")
    device_conf = device_model_conf(args.device, base_info["variant"], args.trainable)
    # Keep the official BF16/SDPA baseline even on hosts that force cuBLAS TF32.
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    from capacity import check_base_all_capacity

    check_base_all_capacity(checkpoint, base_info["variant"], args.trainable)
    from omegaconf import OmegaConf
    from funasr.bin.train_ds import main as funasr_train
    from funasr.register import tables
    from model import JevFinetune  # noqa: F401 -- register the training model

    tables.register("dataset_classes", "JevDataset")(JevDataset)
    output = args.output.expanduser().resolve()
    if output == checkpoint or checkpoint in output.parents:
        raise ValueError("Use an output directory outside the base checkpoint")

    model_conf = dict(jev_checkpoint=str(checkpoint), jev_source=str(source),
                      trainable=args.trainable, active_heads=heads, seq_length=args.seq_length,
                      **device_conf)
    # Preserve the config shape used to resume earlier supervised runs.
    if args.objective == "rlcd":
        model_conf.update(objective="rlcd", sampling_seed=args.seed)
    manifest_sha256 = {name: digest_file(path)
                       for name, path in (("train", train_path), ("validation", valid_path))}
    excluded = checkpoint_excludes(args.trainable)
    config = dict(
        model="JevFinetune", model_conf=model_conf, disable_update=True,
        dataset="JevDataset", train_data_set_list=str(train_path), valid_data_set_list=str(valid_path),
        dataset_conf=dict(batch_type="example", batch_size=1, num_workers=0, pin_memory=False),
        seed=args.seed, device=args.device, enable_tf32=False, output_dir=str(output),
        manifest_sha256=manifest_sha256, base_stat_sha256=base_info["stat_sha256"], excludes=excluded,
        optim="adamw", optim_conf=dict(lr=args.learning_rate, weight_decay=0.01),
        scheduler="steplr", scheduler_conf=dict(step_size=1, gamma=1.0),
        train_conf=dict(
            max_epoch=args.epochs, resume=args.resume, grad_clip=1.0, accum_grad=1,
            use_bf16=False, use_fp16=False,
            log_interval=1, avg_keep_nbest_models_type="loss", keep_nbest_models=1,
            avg_nbest_model=1, effective_save_name_excludes=excluded,
            # The example-count sampler resumes at epoch boundaries.
            validate_interval=sys.maxsize, save_checkpoint_interval=sys.maxsize,
        ),
    )
    previous = None
    if args.resume:
        if not (output / "model.pt").is_file():
            raise ValueError("--resume requires a completed epoch checkpoint in --output")
        previous = OmegaConf.to_container(OmegaConf.load(output / "config.yaml"), resolve=True)
        verify_base_identity(previous, base_info["stat_sha256"])
        for key in ("model_conf", "train_data_set_list", "valid_data_set_list", "manifest_sha256",
                    "seed", "optim_conf", "dataset_conf"):
            if config[key] != previous.get(key):
                raise ValueError(f"Cannot resume with changed {key}")
    if args.trainable == "heads" and len(heads) == 1:
        record_base_receipt(config, checkpoint, previous)
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another trainer is writing to {output}") from error
        funasr_train(**config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-source", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--objective", choices=("sft", "rlcd"), default="sft",
                        help="Supervised fine-tuning or sampled post-SFT calibration")
    parser.add_argument("--trainable", choices=("heads", "adaptor", "all"), default="heads")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Use one BF16 GPU (default), or CPU float32 for Tiny head-only training")
    parser.add_argument("--seq-length", type=int, choices=(2048, 4096, 8192), default=8192)
    parser.add_argument("--epochs", type=int, default=1, help="Total epochs including completed epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--validate-only", action="store_true", help="Check manifest paths, labels and splits")
    checks.add_argument("--check-inputs", action="store_true",
                        help="Decode and pack all training and validation audio on CPU, then exit")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
