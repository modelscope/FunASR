"""Decoupled FunASR encoder feature extractor for training-free KWS.

Kept separate from `matcher.py` so the pure-NumPy matcher has zero heavy dependencies.
All `torch` / `funasr` imports happen lazily inside `SenseVoiceEncoderExtractor`.

Concrete path documented here (verified against `funasr/models/sense_voice/model.py`):
  - Model: `iic/SenseVoiceSmall`
  - Frontend: `WavFrontend` (10 ms STFT frame shift -> `lfr_n=6` => `frame_hop_sec = 0.06` s)
  - Prompt prefix: `SenseVoiceSmall` prepends 4 query embeddings (`language`, `event`,
    `emo`, `textnorm`) before `model.encoder(...)`, so frame 0 of the audio corresponds
    to index 4 of `encoder_out` (`hidden[0, 4:enc_len, :]`).
  - Layer: `model.encoder` final output (`layer_index=-1`) or `model.encoder.encoders[layer_index]`
  - Output shape: `[T, D]` float64 NumPy array (`D = 512` for `iic/SenseVoiceSmall`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ExtractionMeta:
    """Metadata describing an extracted `[T, D]` FunASR encoder trajectory."""

    model_name: str
    layer: str
    frame_hop_sec: float
    sample_rate: int
    shape: tuple[int, int]


class SenseVoiceEncoderExtractor:
    """Extract frozen `[T, D]` encoder hidden states from a named FunASR model & layer."""

    PREFIX_TOKENS = 4  # textnorm_query (1) + language_query (1) + event_emo_query (2)

    def __init__(
        self,
        model_name: str = "iic/SenseVoiceSmall",
        layer_index: int = -1,
        device: str = "cpu",
    ) -> None:
        # Lazy imports keep `matcher.py`, `--synthetic`, and `--heldout-demo` dependency-free.
        import torch  # type: ignore
        from funasr import AutoModel  # type: ignore

        self._torch = torch
        self.model_name = model_name
        self.layer_index = layer_index
        self.auto_model = AutoModel(model=model_name, device=device, disable_update=True)
        self.model = self.auto_model.model
        self.model.eval()
        self.kwargs: dict[str, Any] = self.auto_model.kwargs
        self.frontend = self.kwargs.get("frontend")
        self.tokenizer = self.kwargs.get("tokenizer")
        self.device = self.kwargs.get("device", device)

        # Derive frame hop in seconds from frontend config (SenseVoiceSmall: 10ms * lfr_n=6 -> 0.06s)
        frame_shift_ms = float(getattr(self.frontend, "frame_shift", 10.0))
        lfr_n = int(getattr(self.frontend, "lfr_n", 6))
        self.frame_hop_sec = (frame_shift_ms / 1000.0) * lfr_n
        self.sample_rate = int(getattr(self.frontend, "fs", 16000))

    def _prepare_encoder_inputs(
        self, wav_path: str, language: str = "auto", use_itn: bool = False
    ) -> tuple[Any, Any]:
        from funasr.utils.load_utils import extract_fbank, load_audio_text_image_video  # type: ignore

        audio_list = load_audio_text_image_video(
            wav_path,
            fs=self.sample_rate,
            audio_fs=self.sample_rate,
            data_type="sound",
            tokenizer=self.tokenizer,
        )
        speech, speech_lengths = extract_fbank(
            audio_list, data_type="sound", frontend=self.frontend
        )
        speech = speech.to(device=self.device)
        speech_lengths = speech_lengths.to(device=self.device)

        if hasattr(self.model, "embed") and hasattr(self.model, "lid_dict"):
            lid = self.model.lid_dict.get(language, 0)
            lang_q = self.model.embed(
                self._torch.LongTensor([[lid]]).to(speech.device)
            ).repeat(speech.size(0), 1, 1)
            textnorm = "withitn" if use_itn else "woitn"
            tn_id = self.model.textnorm_dict[textnorm]
            tn_q = self.model.embed(
                self._torch.LongTensor([[tn_id]]).to(speech.device)
            ).repeat(speech.size(0), 1, 1)
            speech = self._torch.cat((tn_q, speech), dim=1)
            speech_lengths = speech_lengths + 1
            emo_q = self.model.embed(
                self._torch.LongTensor([[1, 2]]).to(speech.device)
            ).repeat(speech.size(0), 1, 1)
            input_q = self._torch.cat((lang_q, emo_q), dim=1)
            speech = self._torch.cat((input_q, speech), dim=1)
            speech_lengths = speech_lengths + 3

        return speech, speech_lengths

    def extract_wav(self, wav_path: str, language: str = "auto") -> tuple[np.ndarray, ExtractionMeta]:
        """Load `wav_path`, run frontend + frozen encoder, and return `([T, D], ExtractionMeta)`."""
        speech, speech_lengths = self._prepare_encoder_inputs(wav_path, language=language)
        captured: list[Any] = []
        hook_handle = None
        layer_label = "encoder_out (final)"

        if self.layer_index != -1:
            blocks = getattr(self.model.encoder, "encoders", None)
            if blocks is None or not (-len(blocks) <= self.layer_index < len(blocks)):
                raise IndexError(f"layer_index={self.layer_index} out of range for encoder.encoders")
            target_block = blocks[self.layer_index]
            layer_label = f"encoder.encoders[{self.layer_index}]"

            def _hook(_module: Any, _inp: Any, out: Any) -> None:
                tensor = out[0] if isinstance(out, tuple) else out
                captured.append(tensor.detach().cpu())

            hook_handle = target_block.register_forward_hook(_hook)

        try:
            with self._torch.no_grad():
                enc_out, enc_lens = self.model.encoder(speech, speech_lengths)
                if isinstance(enc_out, tuple):
                    enc_out = enc_out[0]
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        hidden = captured[0] if captured else enc_out.detach().cpu()
        valid_len = int(enc_lens[0].item()) if enc_lens is not None else int(hidden.shape[1])
        prefix = self.PREFIX_TOKENS if hasattr(self.model, "lid_dict") else 0
        traj = hidden[0, prefix:valid_len, :].numpy().astype(np.float64)
        meta = ExtractionMeta(
            model_name=self.model_name,
            layer=layer_label,
            frame_hop_sec=self.frame_hop_sec,
            sample_rate=self.sample_rate,
            shape=(int(traj.shape[0]), int(traj.shape[1])),
        )
        return traj, meta
