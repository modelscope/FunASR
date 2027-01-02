"""VAD segments are batched within batch_size_s and batch_size_threshold_s."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _decode(recordings, device="cuda", **limits):
    """Return the segment lengths in seconds of every ASR batch, and the results."""
    from funasr.auto.auto_model import AutoModel

    am = AutoModel.__new__(AutoModel)
    am.model = MagicMock()
    am.vad_model = MagicMock()
    am.punc_model = None
    am.punc_kwargs = {}
    am.spk_model = None
    am.spk_kwargs = {}
    am.vad_kwargs = {}
    am.kwargs = {
        "device": device,
        "disable_pbar": True,
        "frontend": MagicMock(fs=1000),
        "fs": 1000,
        **limits,
    }
    am._store_base_configs()

    vad_result = []
    speech = []
    for index, lengths in enumerate(recordings):
        ends = np.cumsum(lengths) * 1000
        starts = ends - np.array(lengths) * 1000
        vad_result.append({"key": f"utt{index}", "value": np.stack([starts, ends], 1).tolist()})
        # Every sample holds the position of its segment.
        speech.append(np.repeat(np.arange(len(lengths)), np.array(lengths) * 1000))

    batches = []

    def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
        if model is am.vad_model:
            return vad_result
        batches.append([len(sample) // 1000 for sample in data])
        return [{"text": str(sample[0])} for sample in data]

    am.inference = MagicMock(side_effect=mock_inference)
    with patch(
        "funasr.auto.auto_model.prepare_data_iterator",
        return_value=([item["key"] for item in vad_result], speech),
    ), patch(
        "funasr.auto.auto_model.load_audio_text_image_video", side_effect=lambda data, **_: data
    ):
        results = am.inference_with_vad("dummy_input")
    return batches, results


@pytest.mark.parametrize(
    "lengths, expected",
    [
        # One long turn after many short ones must not pad all of them to its length.
        ([2] * 10 + [50], [[2] * 10, [50]]),
        ([50] + [2] * 10, [[2] * 10, [50]]),
        ([10] * 8, [[10] * 6, [10] * 2]),
        ([5, 10, 15, 20, 25, 30], [[5, 10, 15], [20, 25], [30]]),
        # Longer than the whole budget.
        ([5, 5, 70], [[5, 5], [70]]),
    ],
)
def test_batches_stay_within_batch_size_s(lengths, expected):
    batches, results = _decode([lengths], batch_size_s=60, batch_size_threshold_s=100)

    assert batches == expected
    assert results[0]["text"].split() == [str(i) for i in range(len(lengths))]


def test_segments_over_the_threshold_are_decoded_alone():
    batches, _ = _decode([[5, 40, 5, 40]], batch_size_s=300, batch_size_threshold_s=30)

    assert batches == [[5, 5], [40], [40]]


def test_long_segment_does_not_raise_the_budget_of_later_recordings():
    batches, _ = _decode([[50], [5] * 6], batch_size_s=10, batch_size_threshold_s=60)

    assert batches == [[50], [5, 5], [5, 5], [5, 5]]


def test_cpu_decodes_segments_individually():
    batches, _ = _decode([[5, 5, 5]], device="cpu", batch_size_s=300, batch_size_threshold_s=60)

    assert batches == [[5], [5], [5]]


@pytest.mark.parametrize(
    "lengths, budget, expected",
    [
        ([600, 600, 600], 1, [[0], [1], [2]]),
        ([600, 600, 600], 2, [[0, 1, 2]]),
        ([1200, 500, 400, 100], 1, [[3, 2], [1], [0]]),
        ([], 1, []),
    ],
)
def test_nano_vllm_duration_budget(monkeypatch, lengths, budget, expected):
    import sys
    import weakref
    from types import SimpleNamespace

    import torch

    from funasr.models.fun_asr_nano.inference_vllm_pipeline import FunASRNanoVLLMPipeline

    # Leave gaps between regions so the CTC and speaker offsets are observable.
    segments = []
    audio = np.zeros(16000 * (len(lengths) * 2 + 1), dtype=np.float32)
    for i, length in enumerate(lengths):
        start = 1000 + i * 2000
        end = start + length
        segments.append([start, end])
        audio[start * 16:end * 16] = i + 1

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(EmbedsPrompt=dict))
    monkeypatch.setattr(
        "funasr.utils.load_utils.load_audio_text_image_video", lambda *a, **kw: audio
    )
    batches = []
    refs = []
    live_counts = []

    def build_embeds(samples, *args, **kwargs):
        embeds = samples.clone()
        refs.append(weakref.ref(embeds))
        live_counts.append(sum(ref() is not None for ref in refs))
        return embeds

    def generate(prompts, *args, **kwargs):
        markers = [int(p["prompt_embeds"][0]) - 1 for p in prompts]
        batches.append(markers)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=str(i))]) for i in markers]

    model = FunASRNanoVLLMPipeline.__new__(FunASRNanoVLLMPipeline)
    model.sample_rate = 16000
    model.device = "cpu"
    model.vad_model = SimpleNamespace(generate=lambda **kw: [{"value": segments}])
    model.asr_engine = SimpleNamespace(
        _encode_audio=lambda x: (x, None, None, None),
        _build_input_embeds=build_embeds,
        vllm_engine=SimpleNamespace(generate=generate),
        frontend=None,
        audio_encoder=lambda speech, lens: (speech, lens),
        ctc_decoder=lambda speech, lens: (speech, lens),
        ctc=SimpleNamespace(log_softmax=lambda x: x),
        ctc_tokenizer=SimpleNamespace(encode=lambda text: [int(text)], decode=lambda ids: str(ids[0])),
        blank_id=99,
    )
    monkeypatch.setattr(
        "funasr.utils.load_utils.extract_fbank",
        lambda samples, **kw: (samples[:1].reshape(1, 1, 1), torch.tensor([1])),
    )

    def align(logits, ids, blank):
        assert int(logits[0, 0]) == int(ids[0]) + 1
        return [{"token": int(ids[0]), "start_time": 1, "end_time": 2}]

    monkeypatch.setattr("funasr.models.fun_asr_nano.tools.utils.align_tokens", align)
    model.spk_model = SimpleNamespace(
        generate=lambda input, **kw: [
            {"spk_embedding": torch.tensor([[chunk[0], 1.0]])} for chunk in input
        ]
    )
    cluster_calls = []

    def cluster(embeddings, oracle_num):
        cluster_calls.append(embeddings[:, 0].tolist())
        return np.zeros(len(embeddings), dtype=int)

    model.cb_model = cluster
    result = model.generate("sample.wav", batch_size_s=budget)[0]

    assert batches == expected
    assert live_counts == [n for batch in expected for n in range(1, len(batch) + 1)]
    assert all(ref() is None for ref in refs)
    assert result["text"] == " ".join(str(i) for i in range(len(lengths)))
    if not lengths:
        assert result == {"key": "sample", "text": "", "timestamp": []}
        assert not cluster_calls
        return

    assert cluster_calls == [list(range(1, len(lengths) + 1))]
    assert [s["text"] for s in result["sentence_info"]] == [str(i) for i in range(len(lengths))]
    assert [[s["start"], s["end"]] for s in result["sentence_info"]] == segments
    assert [s["spk"] for s in result["sentence_info"]] == [0] * len(lengths)
    assert [t["token"] for t in result["timestamp"]] == [str(i) for i in range(len(lengths))]
    assert [t["start_time"] for t in result["timestamp"]] == pytest.approx(
        [start / 1000 + 0.06 for start, _ in segments]
    )
    assert [t["end_time"] for t in result["timestamp"]] == pytest.approx(
        [start / 1000 + 0.12 for start, _ in segments]
    )
