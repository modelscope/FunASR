from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from funasr.register import tables


@tables.register("model_classes", "Qwen-Audio-Jev")
class QwenAudioJev(torch.nn.Module):
    """Run the checkpoint-aligned Jev frontend and decision model in its own process."""

    def __init__(self, jev_checkpoint=None, jev_work_dir=None, jev_seq_length=2048,
                 device="cuda:0", **kwargs):
        super().__init__()
        if not jev_checkpoint or not Path(jev_checkpoint).expanduser().is_dir():
            raise ValueError("jev_checkpoint must be an existing local Jev checkpoint directory")
        self.gpus = 0 if device == "cpu" else 1
        if self.gpus and (device not in ("cuda", "cuda:0") or torch.cuda.device_count() != 1):
            raise ValueError("Qwen-Audio-Jev requires exactly one visible CUDA GPU; select cuda:0")
        try:
            from qwen_audio_jev.hf_runner import JevModel
        except ModuleNotFoundError as exc:
            if exc.name != "qwen_audio_jev":
                raise
            raise ImportError(
                "Install the Jev SDK wheel with the [hf] extra from "
                "https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest"
            ) from exc
        self.checkpoint = str(Path(jev_checkpoint).expanduser().resolve())
        self.work_dir = Path(jev_work_dir).expanduser().resolve() if jev_work_dir else None
        self.seq_length = jev_seq_length
        self.runner = JevModel
        self.runner(self.checkpoint, seq_length=self.seq_length, gpus=self.gpus).preflight()
        # AutoModel tracks the device of its first parameter. Weights belong to the worker.
        self._device_anchor = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def inference(self, data_in, key, jev_base_dir=None, **kwargs):
        def run(directory):
            runner = self.runner(self.checkpoint, work_dir=directory, seq_length=self.seq_length,
                                 gpus=self.gpus)
            # The SDK can load the weights once for an ordered batch. Keep the
            # single-request path for older SDKs and singleton batches.
            infer_batch = getattr(runner, "infer_batch", None)
            if len(data_in) > 1 and callable(infer_batch):
                decisions = infer_batch(data_in, base_dir=jev_base_dir)
            else:
                decisions = (runner.infer(request, base_dir=jev_base_dir) for request in data_in)
            return [{"key": name, "decision": decision}
                    for name, decision in zip(key, decisions, strict=True)], {}

        if self.work_dir is not None:
            return run(self.work_dir)
        with TemporaryDirectory(prefix="funasr-jev-") as directory:
            try:
                return run(directory)
            except RuntimeError as exc:
                raise RuntimeError("Jev inference failed. Set jev_work_dir to retain private worker logs.") from exc
