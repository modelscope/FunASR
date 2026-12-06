"""Train Jev decision heads and backbone with FunASR's trainer."""
from pathlib import Path

import torch
from torch import nn

from funasr.register import tables
from qwen_audio_jev.training import decision_states, supervised_loss


def load_processor(jev_checkpoint, jev_source, seq_length):
    from funasr.frontends.whisper_frontend import WhisperFrontend
    from qwen_audio_jev.hf import processing_jev

    package = Path(jev_source).expanduser().resolve() / "src" / "qwen_audio_jev"
    if not Path(processing_jev.__file__).resolve().is_relative_to(package):
        raise ValueError("The imported qwen_audio_jev package does not match jev_source")
    checkpoint = Path(jev_checkpoint).expanduser().resolve()
    processor = processing_jev.JevProcessor.from_pretrained(checkpoint, max_length=seq_length)
    # Bind the training runtime's frontend before the processor tries to import
    # its vendored inference-only FunASR under the same package name.
    processor.frontend = WhisperFrontend(
        n_mels=128, do_pad_trim=False, filters_path=str(processor.mel_filters_path)
    )
    return processor


def pack_request(processor, request):
    if request.get("streaming"):
        from qwen_audio_jev.hf.streaming_jev import streaming_inputs

        return streaming_inputs(
            processor, request, pad_final_chunk=request.get("pad_final_chunk", False)
        )[0]
    return processor(request)


def _load_components(jev_checkpoint, jev_source, seq_length):
    from qwen_audio_jev.hf import JevForAudioDecision
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint

    checkpoint = Path(jev_checkpoint).expanduser().resolve()
    inspect_hf_checkpoint(checkpoint)
    processor = load_processor(checkpoint, jev_source, seq_length)
    jev = JevForAudioDecision.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    )
    return jev, processor


@tables.register("model_classes", "JevFinetune")
class JevFinetune(nn.Module):
    """Accept labelled requests and return FunASR's (loss, stats, weight)."""

    def __init__(
        self, jev_checkpoint, jev_source, active_heads=("choice", "noul", "score"),
        trainable="heads", seq_length=8192, **kwargs,
    ):
        super().__init__()
        if trainable not in {"heads", "adaptor", "all"}:
            raise ValueError("trainable must be heads, adaptor or all")
        if seq_length not in (2048, 4096, 8192):
            raise ValueError("seq_length must be 2048, 4096 or 8192")
        if isinstance(active_heads, str):
            active_heads = [active_heads]
        self.active_heads = frozenset(active_heads)
        if not self.active_heads or self.active_heads.difference({"choice", "noul", "score"}):
            raise ValueError("active_heads must select at least one of choice, noul and score")
        self.trainable = trainable
        self.jev, self.processor = _load_components(jev_checkpoint, jev_source, seq_length)

        self.jev.requires_grad_(trainable == "all")
        for task in self.active_heads:
            getattr(self.jev.jev_decision_head, task).requires_grad_(True)
        if trainable == "adaptor":
            self.jev.audio_adaptor.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.trainable == "heads":
            # The reference keeps the backbone deterministic throughout head-only SFT.
            self.jev.eval()
        return self

    def logits_for_request(self, request):
        task = request["task"]
        if self.training and task not in self.active_heads:
            raise ValueError(f"Task {task!r} is absent from active_heads")
        if request.get("streaming") and self.jev.config.variant != "tiny":
            raise ValueError("Streaming requires a streaming-trained Tiny checkpoint")
        inputs = pack_request(self.processor, request).to(next(self.jev.parameters()).device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable != "heads"):
            states = decision_states(self.jev, inputs)
        return getattr(self.jev.jev_decision_head, task)(states)

    def forward(self, rows):
        if not rows:
            raise ValueError("Cannot train on an empty batch")
        losses = []
        for row in rows:
            request = row["request"]
            logits = self.logits_for_request(request)
            losses.append(supervised_loss(
                logits, request, row["target"], row.get("supervision_mask")
            ))
        # Each recording is one example. Its masked streaming steps have already
        # been averaged by Jev's supervised_loss.
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Jev training loss")
        weight = torch.tensor(len(rows), device=loss.device)
        return loss, {"loss": loss.detach()}, weight
