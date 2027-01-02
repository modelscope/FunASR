from types import SimpleNamespace

import pytest
import torch

from funasr.models.fun_asr_nano import model as nano_model


class _FakeLLM:
    def __init__(self):
        self.config = SimpleNamespace(pad_token_id=None, eos_token_id=0)
        self.calls = 0

    def to(self, _dtype):
        return self

    def generate(self, **kwargs):
        self.calls += 1
        return torch.full((len(kwargs["inputs_embeds"]), 1), 10 + self.calls)


class _FakeTokenizer:
    def encode(self, text):
        return [1]

    def batch_decode(self, generated_ids, **_kwargs):
        return [f"text-{int(row[-1])}" for row in generated_ids]


class _FakeCTCDecoder:
    def __call__(self, encoder_out, encoder_out_lens):
        logits = torch.tensor(
            [[[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]],
            dtype=torch.float32,
        )
        return logits, encoder_out_lens


class _FakeCTC:
    def log_softmax(self, decoder_out):
        return decoder_out


class _FakeCTCTokenizer:
    def decode(self, token_ids):
        return "".join(str(token_id) for token_id in token_ids)

    def encode(self, text):
        return [1] if text else []


def test_ctc_decoder_multi_segment_input_uses_single_segment_fallback(monkeypatch):
    instance = object.__new__(nano_model.FunASRNano)
    torch.nn.Module.__init__(instance)
    instance.ctc_decoder = _FakeCTCDecoder()
    instance.ctc = _FakeCTC()
    instance.ctc_tokenizer = _FakeCTCTokenizer()
    instance.blank_id = 0
    instance.llm = _FakeLLM()

    prepare_calls = []

    def fake_inference_prepare(
        data_in,
        data_lengths=None,
        key=None,
        tokenizer=None,
        frontend=None,
        **_kwargs,
    ):
        if len(data_in) > 1:
            raise NotImplementedError("batch decoding is not implemented")
        prepare_calls.append((data_in[0], key[0]))
        return (
            torch.zeros(1, 2, 4),
            {"assistant": [f"label-{data_in[0]}"]},
            {"attention_mask": torch.ones(1, 2, dtype=torch.long)},
            torch.empty(1, 0, dtype=torch.long),
            {
                "encoder_out": torch.zeros(1, 2, 3),
                "encoder_out_lens": torch.tensor([2]),
                "batch_data_time": 1.0,
            },
        )

    monkeypatch.setattr(instance, "inference_prepare", fake_inference_prepare)
    monkeypatch.setattr(
        nano_model,
        "forced_align",
        lambda _logits, target_ids, _blank_id: [
            {"token": int(target_ids[0]), "start_time": 0.0, "end_time": 1.0}
        ],
    )

    results, meta = instance.inference_llm(
        ["seg-a", "seg-b"],
        key=["key-a", "key-b"],
        tokenizer=_FakeTokenizer(),
        frontend=None,
        device="cpu",
        llm_dtype="fp32",
    )

    assert prepare_calls == [("seg-a", "key-a"), ("seg-b", "key-b")]
    assert [result["key"] for result in results] == ["key-a", "key-b"]
    assert [result["text"] for result in results] == ["text-11", "text-12"]
    assert all("timestamps" in result for result in results)
    assert meta["batch_data_time"] == 2.0


def _make_nano(monkeypatch, ctc):
    instance = object.__new__(nano_model.FunASRNano)
    torch.nn.Module.__init__(instance)
    instance.ctc_decoder = _FakeCTCDecoder() if ctc else None
    instance.ctc = _FakeCTC()
    instance.ctc_tokenizer = _FakeCTCTokenizer()
    instance.blank_id = 0
    instance.llm = _FakeLLM()
    instance.llm.model = SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(2, 4))
    instance.use_low_frame_rate = False
    instance.encode = instance.audio_adaptor = lambda speech, lengths: (speech, lengths)
    monkeypatch.setattr(
        nano_model, "extract_fbank", lambda *a, **kw: (torch.zeros(1, 2, 4), torch.tensor([2]))
    )
    monkeypatch.setattr(
        nano_model,
        "forced_align",
        lambda *a: [{"token": 1, "start_time": 0.0, "end_time": 1.0}],
    )
    return instance


@pytest.mark.parametrize("ctc", [True, False])
def test_cached_encoder_outputs_reach_the_llm_in_segment_order(monkeypatch, ctc):
    instance = _make_nano(monkeypatch, ctc)
    cached = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    received = []

    def generate(inputs_embeds, **kwargs):
        received.append(inputs_embeds[:, 1:3])
        return torch.ones(len(inputs_embeds), 1, dtype=torch.long)

    instance.encode = lambda *_: pytest.fail("cached speech was encoded again")
    instance.audio_adaptor = lambda features, lengths: (features + 1, lengths)
    instance.llm.generate = generate
    options = dict(
        key=["a", "b"],
        tokenizer=_FakeTokenizer(),
        frontend=SimpleNamespace(fs=16000, frame_shift=10, lfr_n=6),
        device="cpu",
        audio_embedding=cached,
        audio_embedding_lens=torch.tensor([2, 2]),
    )
    data = [torch.ones(160), torch.ones(160)]
    instance.inference(data, **options)
    torch.testing.assert_close(torch.cat(received), cached + 1)

    with pytest.raises(ValueError, match="per segment"):
        instance.inference(data, **dict(options, audio_embedding=cached[:1]))


@pytest.mark.parametrize("ctc", [True, False])
def test_hotwords_do_not_fill_a_silent_channel_or_drop_quiet_audio(monkeypatch, ctc):
    instance = _make_nano(monkeypatch, ctc)
    options = dict(
        tokenizer=_FakeTokenizer(),
        frontend=SimpleNamespace(fs=16000, frame_shift=10, lfr_n=6),
        device="cpu",
        hotwords=["滨海新区"],
    )
    zero = torch.zeros(16000)
    quiet = zero.clone()
    quiet[-1] = 1e-9
    keys = ["silent-left", "quiet", "silent-right"]
    rows, _ = instance.inference([zero, quiet, zero], key=keys, **options)
    assert [row["key"] for row in rows] == keys
    assert [row["text"] for row in rows] == ["", "text-11", ""]
    for row in (rows[0], rows[2]):
        assert row["text_tn"] == ""
        if ctc:
            assert row["ctc_text"] == ""
            assert row["timestamps"] == row["ctc_timestamps"] == []
        else:
            assert "timestamps" not in row
    if ctc:
        assert rows[1]["timestamps"] and rows[1]["ctc_timestamps"]
    rows, _ = instance.inference([zero, zero], key=["a", "b"], **options)
    assert [row["text"] for row in rows] == ["", ""]
    assert instance.llm.calls == 1

    rows, _ = instance.inference([zero], key=["continuation"], prev_text="prefix ", **options)
    assert rows[0]["text"] == "prefix text-12"

    monkeypatch.setattr(nano_model, "load_audio_text_image_video", lambda *a, **kw: [quiet])
    rows, _ = instance.inference(["sample.wav"], key=["list"], **options)
    assert rows[0]["text"] == "text-13"


@pytest.mark.parametrize("standalone", [True, False])
@pytest.mark.parametrize("failure", ["empty_alignment", "no_ids", "exception"])
def test_vllm_pipeline_keeps_unaligned_speech(monkeypatch, standalone, failure):
    """Keep the VAD span for one failed segment and CTC times for its neighbors."""
    from funasr.models.fun_asr_nano.inference_vllm_pipeline import FunASRNanoVLLMPipeline

    def encode(text):
        if text == "好":
            return [1]
        if failure == "exception":
            raise ValueError("tokenization failed")
        return [] if failure == "no_ids" else [1, 2, 3]

    def align(logits, ids, blank):
        # Like align_tokens, return no items if the transcript cannot fit.
        if len(ids) > len(logits):
            return []
        return [{"token": 1, "start_time": 0, "end_time": 1, "score": 0.9}]

    monkeypatch.setattr("funasr.models.fun_asr_nano.tools.utils.align_tokens", align)
    monkeypatch.setattr(
        "funasr.utils.load_utils.extract_fbank",
        lambda *a, **kw: (torch.zeros(1, 1, 4), torch.tensor([1])),
    )
    monkeypatch.setattr(
        "funasr.utils.load_utils.load_audio_text_image_video", lambda *a, **kw: torch.zeros(64000)
    )

    segments = [[2000, 2090]] if standalone else [[1000, 1090], [2000, 2090], [3000, 3090]]
    texts = ["下一句"] if standalone else ["好", "下一句", ""]
    pipeline = FunASRNanoVLLMPipeline.__new__(FunASRNanoVLLMPipeline)
    pipeline.device = "cpu"
    pipeline.sample_rate = 16000
    pipeline.spk_model = None
    pipeline.vad_model = SimpleNamespace(generate=lambda **kw: [{"value": segments}])
    pipeline._decode_batch = lambda *a, **kw: texts
    pipeline.asr_engine = SimpleNamespace(
        frontend=None,
        blank_id=0,
        audio_encoder=lambda x, lengths: (x, lengths),
        ctc_decoder=lambda x, lengths: (x, lengths),
        ctc=SimpleNamespace(log_softmax=lambda x: x),
        ctc_tokenizer=SimpleNamespace(encode=encode, decode=lambda ids: "好"),
    )

    result = pipeline.generate("example.wav")[0]
    assert result["text"] == ("下一句" if standalone else "好 下一句")
    spans = result["timestamp"]
    assert len(spans) == (1 if standalone else 2)
    assert spans[-1] == {"token": "下一句", "start_time": 2.0, "end_time": 2.09}
    if not standalone:
        assert spans[0] == {"token": "好", "start_time": 1.0, "end_time": 1.06, "score": 0.9}


@pytest.mark.parametrize("pipeline", [False, True])
def test_nano_vllm_ctc_without_torchaudio(monkeypatch, pipeline):
    from funasr.models.fun_asr_nano.inference_vllm import FunASRNanoVLLM
    from funasr.models.fun_asr_nano.inference_vllm_pipeline import FunASRNanoVLLMPipeline
    from funasr.models.fun_asr_nano.tools import utils

    monkeypatch.setattr(utils, "torchaudio_available", lambda: False)
    monkeypatch.setattr(utils, "require_torchaudio", lambda *args: pytest.fail("torchaudio unavailable"))
    # The blank between the two copies of 好 must survive alignment.
    probs = torch.tensor([[[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]])
    features = probs.log(), torch.tensor([3])
    engine = SimpleNamespace(
        frontend=None,
        audio_encoder=lambda x, lengths: (x, lengths),
        ctc_decoder=lambda x, lengths: (x, lengths),
        ctc=SimpleNamespace(log_softmax=lambda x: x),
        ctc_tokenizer=SimpleNamespace(encode=lambda text: [1, 1], decode=lambda ids: "好"),
        blank_id=0,
    )
    if pipeline:
        monkeypatch.setattr("funasr.utils.load_utils.extract_fbank", lambda *a, **kw: features)
        runner = SimpleNamespace(device="cpu", asr_engine=engine)
        spans = FunASRNanoVLLMPipeline._compute_all_timestamps(
            runner, [torch.zeros(2880).numpy()], [[2000, 2180]], ["好好"]
        )
        offset = 2.0
    else:
        spans = FunASRNanoVLLM._compute_timestamps(engine, *features, "好好")
        offset = 0.0

    assert [item["token"] for item in spans] == ["好", "好"]
    assert [item["start_time"] for item in spans] == pytest.approx([offset, offset + 0.12])
    assert [item["end_time"] for item in spans] == pytest.approx([offset + 0.06, offset + 0.18])


def test_nano_ctc_without_torchaudio(monkeypatch):
    from funasr.models.fun_asr_nano.tools import utils

    monkeypatch.setattr(utils, "torchaudio_available", lambda: False)
    # The blank separating repeated labels must not be included in either span.
    path = [2, 0, 0, 2, 0, 1, 2]
    probs = torch.full((len(path), 3), 0.05)
    probs[torch.arange(len(path)), path] = 0.9
    probs[1] = torch.tensor([0.6, 0.2, 0.2])
    assert nano_model.forced_align(probs.log(), torch.tensor([0, 0, 1]), blank=2) == [
        {"token": 0, "start_time": 1, "end_time": 3, "score": 0.9},
        {"token": 0, "start_time": 4, "end_time": 5, "score": 0.9},
        {"token": 1, "start_time": 5, "end_time": 6, "score": 0.9},
    ]


@pytest.mark.parametrize("ids", [[], [0, 0], [2], [-1], [3], [0, 1, 0]])
def test_nano_without_torchaudio_does_not_invent_alignment(monkeypatch, ids):
    from funasr.models.fun_asr_nano.tools import utils

    monkeypatch.setattr(utils, "torchaudio_available", lambda: False)
    targets = torch.tensor(ids, dtype=torch.long)
    assert nano_model.forced_align(torch.zeros(2, 3), targets, blank=2) == []


def test_nano_without_torchaudio_rejects_partial_traceback(monkeypatch):
    from funasr.models.fun_asr_nano.tools import utils

    monkeypatch.setattr(utils, "torchaudio_available", lambda: False)
    # Label 1 is impossible on every frame, even though the final label is likely.
    probs = torch.tensor([[0.1, 0.0, 0.9], [0.1, 0.0, 0.9]])
    assert nano_model.forced_align(probs.log(), torch.tensor([1, 2])) == []
