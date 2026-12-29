"""Check the lifetime of speaker windows in the two offline inference pipelines."""

import gc
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from funasr.auto.auto_model import AutoModel
from funasr.models.fun_asr_nano.inference_vllm_pipeline import FunASRNanoVLLMPipeline


@pytest.mark.parametrize("pipeline", ["auto", "nano"])
def test_speaker_audio_released_before_clustering(pipeline, monkeypatch):
    # The first turn produces two overlapping views. The other two require padding.
    vad = [{"key": "sample", "value": [[0, 2100], [2100, 3000], [3000, 4200]]}]
    audio = np.zeros(67200, dtype=np.float32)
    waveform_refs = []

    def embed(input, **kwargs):
        waveform_refs.extend(weakref.ref(chunk) for chunk in input)
        return [{"spk_embedding": torch.ones(len(input), 2)}]

    def cluster(embeddings, oracle_num):
        assert len(waveform_refs) == len(embeddings) == 4
        gc.collect()
        assert all(ref() is None for ref in waveform_refs)
        return np.array([0, 0, 1, 0])

    if pipeline == "auto":
        model = AutoModel.__new__(AutoModel)
        model.kwargs = {"device": "cpu", "disable_pbar": True, "frontend": None}
        model.spk_kwargs = {}
        model.vad_kwargs = {}
        model.punc_model = None
        model.spk_mode = "vad_segment"
        model.model = object()
        model.vad_model = vad_model = object()
        model.spk_model = speaker = object()
        model.cb_model = cluster

        def infer(data, model=None, **kwargs):
            if model is vad_model:
                return vad
            if model is speaker:
                return embed(data)
            return [{"text": "test"}]

        model.inference = infer
        result = model.inference_with_vad(audio)[0]
    else:
        # Only the orchestration is under test. No vLLM installation or weights.
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
        monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(EmbedsPrompt=dict))
        monkeypatch.setattr("funasr.utils.load_utils.load_audio_text_image_video", lambda *a, **kw: audio)
        model = FunASRNanoVLLMPipeline.__new__(FunASRNanoVLLMPipeline)
        model.sample_rate = 16000
        model.vad_model = SimpleNamespace(generate=lambda **kw: vad)
        model.spk_model = SimpleNamespace(generate=embed)
        model.cb_model = cluster
        output = SimpleNamespace(outputs=[SimpleNamespace(text="test")])
        model.asr_engine = SimpleNamespace(
            _encode_audio=lambda x: (x, None, None, None),
            _build_input_embeds=lambda x, *a, **kw: x,
            vllm_engine=SimpleNamespace(generate=lambda prompts, *a, **kw: [output] * len(prompts)),
            ctc_decoder=None,
        )
        result = model._process_one("sample.wav")

    sentences = result["sentence_info"]
    assert [s["spk"] for s in sentences] == [0, 1, 0]
    assert [[s["start"], s["end"]] for s in sentences] == vad[0]["value"]
