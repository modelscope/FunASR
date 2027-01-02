"""Audio byte and waveform routing tests without model downloads."""

import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
import wave

import numpy as np
import pytest
import torch

from funasr.auto import auto_model
from funasr.auto.auto_model import AutoModel, prepare_data_iterator
from funasr.utils import load_utils


def _ambiguous_pcm():
    data = bytearray(6400)
    for offset in (0, 417):
        data[offset : offset + 4] = b"\xff\xfb\x90\x00"
    return bytes(data)


def _expected(data):
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _forbid_decode(*args, **kwargs):
    raise AssertionError("container decoding must not run for explicit PCM")


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x00\x80\xff\xff\x00\x00\x01\x00\xff\x7f",
        b"RIFF\x00\x00\x00\x00WAVE\x00\x00",
        b"ID3\x00",
        _ambiguous_pcm(),
    ],
    ids=["empty", "limits", "wav-like", "id3-like", "mpeg-like"],
)
def test_explicit_pcm_never_probes_or_decodes(data, monkeypatch):
    monkeypatch.setattr(load_utils, "_is_audio_container", _forbid_decode)
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    actual = load_utils.load_bytes(data, input_format="pcm_s16le")
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, _expected(data))


def test_ambiguous_pcm_really_matches_automatic_container_detection(monkeypatch):
    data = _ambiguous_pcm()
    assert load_utils._is_audio_container(data)
    decoded = np.array([0.25, -0.25], dtype=np.float32)
    monkeypatch.setattr(
        load_utils, "load_audio_text_image_video", lambda *a, **kw: decoded
    )
    np.testing.assert_array_equal(load_utils.load_bytes(data), decoded)


@pytest.mark.parametrize("value", ["pcm", "wav", None])
def test_invalid_byte_format_is_rejected(value):
    with pytest.raises(ValueError, match="input_format"):
        load_utils.load_bytes(b"\x00\x00", input_format=value)


def test_partial_pcm_sample_is_rejected_without_probing(monkeypatch):
    monkeypatch.setattr(load_utils, "_is_audio_container", _forbid_decode)
    with pytest.raises(ValueError, match="complete 2-byte samples"):
        load_utils.load_bytes(b"\x00", input_format="pcm_s16le")


@pytest.mark.parametrize("batch", [False, True])
def test_iterator_decodes_explicit_pcm_and_preserves_keys(batch, monkeypatch):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    data = _ambiguous_pcm()
    value = [data, data] if batch else data
    keys, samples = prepare_data_iterator(
        value, input_format="pcm_s16le", key="session"
    )
    assert keys == ["session"] * (2 if batch else 1)
    for sample in samples:
        np.testing.assert_array_equal(sample, _expected(data))


def test_multimodal_iterator_forwards_byte_format(monkeypatch):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    data = _ambiguous_pcm()
    keys, values = prepare_data_iterator(
        ([data], ["context"]), data_type=("sound", "text"),
        input_format="pcm_s16le"
    )
    assert len(keys) == len(values) == 1
    np.testing.assert_array_equal(values[0][0], _expected(data))
    assert values[0][1] == "context"


def test_default_batch_uses_scalar_detection_for_ambiguous_pcm(monkeypatch):
    data = _ambiguous_pcm()
    decoded = np.array([0.25, -0.25], dtype=np.float32)
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", lambda *a, **kw: decoded)
    _, scalar = prepare_data_iterator(data)
    _, batch = prepare_data_iterator([data])
    np.testing.assert_array_equal(batch[0], scalar[0])
    np.testing.assert_array_equal(batch[0], decoded)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("input_kind", ["array", "pcm"])
def test_batch_automatic_keys_identify_each_input(container, input_kind):
    arrays = [np.zeros(3200, np.float32), np.ones(3200, np.float32)]
    data = arrays if input_kind == "array" else [b"\x00\x00" * 3200, b"\x01\x00" * 3200]
    # Repeated input objects also represent separate batch entries.
    data = container([data[0], data[1], data[0]])
    options = {} if input_kind == "array" else {"input_format": "pcm_s16le"}
    keys, values = prepare_data_iterator(data, **options)
    assert len(keys) == len(values) == 3
    assert len(set(keys)) == 3
    assert all(key.startswith("rand_key_") for key in keys)
    for original, value in zip(data, values):
        if input_kind == "array":
            assert value is original
        else:
            np.testing.assert_array_equal(value, _expected(original))


@pytest.mark.parametrize("key", ["session", ""])
def test_array_batch_preserves_explicit_key(key):
    data = [np.zeros(3200, np.float32), np.ones(3200, np.float32)]
    keys, values = prepare_data_iterator(data, key=key)
    assert keys == [key, key]
    assert values is data


def test_mixed_batch_does_not_reuse_path_key_for_arrays(tmp_path):
    path = tmp_path / "recording.wav"
    path.touch()
    waveform = np.zeros(3200, np.float32)
    data = [waveform, str(path), waveform, waveform]
    keys, values = prepare_data_iterator(data)
    assert keys[1] == "recording"
    assert len(set(keys)) == len(data)
    assert all(keys[index].startswith("rand_key_") for index in (0, 2, 3))
    assert values is data


def test_batch_path_keys_keep_existing_basename_behavior(tmp_path):
    paths = [tmp_path / name / "recording.wav" for name in ("first", "second")]
    for path in paths:
        path.parent.mkdir()
        path.touch()
    data = [str(path) for path in paths]
    keys, values = prepare_data_iterator(data)
    assert keys == ["recording", "recording"]
    assert values is data


@pytest.mark.parametrize("data_type", [None, "sound"])
def test_audio_pathlike_uses_filename_and_preserves_mixed_inputs(tmp_path, data_type):
    path = tmp_path / "录音.wav"
    path.touch()
    assert prepare_data_iterator(path, data_type=data_type) == (["录音"], [str(path)])

    samples = np.zeros(160, dtype=np.float32)
    data = [path, samples]
    keys, values = prepare_data_iterator(data, data_type=data_type)
    assert keys[0] == "录音" and keys[1].startswith("rand_key_")
    assert values[0] == str(path) and values[1] is samples
    assert data[0] is path
    assert prepare_data_iterator(path, data_type="text")[1][0] is path


def test_scp_filelist_skips_blank_lines(tmp_path):
    list_path = tmp_path / "wav.scp"
    list_path.write_text("utt1 /a.wav\n\n \t \nutt2 /b.wav\n", encoding="utf-8")
    keys, values = prepare_data_iterator(str(list_path))
    assert keys == ["utt1", "utt2"]
    assert values == ["/a.wav", "/b.wav"]


def test_jsonl_filelist_skips_blank_lines(tmp_path):
    list_path = tmp_path / "data.jsonl"
    list_path.write_text(
        '{"key": "k1", "source": "/a.wav"}\n\n \t \n{"key": "k2", "source": "/b.wav"}\n',
        encoding="utf-8",
    )
    keys, values = prepare_data_iterator(str(list_path))
    assert keys == ["k1", "k2"]
    assert values == ["/a.wav", "/b.wav"]


@pytest.mark.parametrize("suffix", [".scp", ".jsonl", ".JSONL", ".JsOnL"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_filelist_preserves_keys_and_paths(tmp_path, suffix, encoding):
    path = tmp_path / ("录音" + suffix)
    if suffix == ".scp":
        text = "utt1 ./早 上.wav\r\n \t\r\nutt2 ./b.wav\r\n"
    else:
        text = (
            '{"key": "utt1", "source": "./早 上.wav"}\r\n \t\r\n'
            '{"key": "utt2", "source": "./b.wav"}\r\n'
        )
    path.write_bytes(text.encode(encoding))
    assert prepare_data_iterator(str(path)) == (["utt1", "utt2"], ["./早 上.wav", "./b.wav"])


def test_jsonl_invalid_record_is_not_skipped(tmp_path):
    import json

    path = tmp_path / "data.JSONL"
    path.write_bytes(b'\r\n{"source": "a.wav"}\r\ninvalid\r\n')
    with pytest.raises(json.JSONDecodeError):
        prepare_data_iterator(str(path))


class _RecordingModel(torch.nn.Module):
    def __init__(self, vad=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.vad = vad
        self.segments = []
        self.calls = []

    def inference(self, data_in, key, **kwargs):
        self.calls.append((data_in, kwargs))
        if self.vad:
            results = [{"key": k, "value": self.segments} for k in key]
        else:
            results = [{"key": k, "text": "ok"} for k in key]
        return results, {"batch_data_time": 0.2}


def _wrapper(vad=False, default_format=None):
    wrapper = AutoModel.__new__(AutoModel)
    wrapper.model = _RecordingModel()
    wrapper.vad_model = _RecordingModel(vad=True) if vad else None
    wrapper.punc_model = None
    wrapper.spk_model = None
    wrapper.kwargs = {
        "device": "cpu", "disable_pbar": True, "model": "pcm-routing-probe",
        "frontend": SimpleNamespace(fs=16000), "ncpu": torch.get_num_threads(),
    }
    if default_format is not None:
        wrapper.kwargs["input_format"] = default_format
    wrapper.vad_kwargs = {"device": "cpu", "disable_pbar": True}
    wrapper._store_base_configs()
    return wrapper


def _wav_buffer(pcm, sample_rate=16000):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


class _LoadingModel(_RecordingModel):
    def inference(self, data_in, key, **kwargs):
        fs = kwargs.get("fs", 16000)
        waveforms = load_utils.load_audio_text_image_video(data_in, fs=16000, audio_fs=fs)
        # Feature extraction needs shaped waveforms.
        assert all(waveform.shape[0] > 0 for waveform in waveforms)
        return super().inference(waveforms, key, **kwargs)


@pytest.mark.parametrize("vad", [False, True])
@pytest.mark.parametrize("encoding", ["wav", "auto-pcm", "pcm_s16le"])
def test_generate_audio_byte_batches_match_scalar_uploads(vad, encoding, monkeypatch):
    sample_count = 16000 if encoding == "wav" else 500
    pcm = [np.full(sample_count, value, dtype="<i2").tobytes() for value in (8192, -4096)]
    inputs = [_wav_buffer(data) for data in pcm] if encoding == "wav" else pcm
    options = {"input_format": "pcm_s16le"} if encoding == "pcm_s16le" else {}
    if options:
        monkeypatch.setattr(load_utils, "_is_audio_container", _forbid_decode)

    conversions = []

    def load_bytes(data, **kwargs):
        conversions.append(data)
        return load_utils.load_bytes(data, **kwargs)

    monkeypatch.setattr(auto_model, "load_bytes", load_bytes)
    wrapper = _wrapper(vad)
    wrapper.model = _LoadingModel()
    if vad:
        wrapper.vad_model = _LoadingModel(vad=True)
        wrapper.vad_model.segments = [[0, 25]]
    recorders = [wrapper.vad_model, wrapper.model] if vad else [wrapper.model]

    def received(recorder):
        waveforms = [
            (waveform.numpy(), kwargs.get("fs", 16000))
            for batch, kwargs in recorder.calls
            for waveform in batch
        ]
        recorder.calls.clear()
        return waveforms

    for data in inputs:
        wrapper.generate(input=data, fs=16000, **options)
    expected = [received(recorder) for recorder in recorders]
    for (waveform, rate), original in zip(expected[0], pcm):
        np.testing.assert_array_equal(waveform, _expected(original))
        assert (len(waveform), rate) == (sample_count, 16000)

    for container, keys, batch_size in [(list, ["a", "b", "c"], 2), (tuple, None, 1)]:
        conversions.clear()
        batch = container([*inputs, inputs[0]])
        rows = wrapper.generate(input=batch, key=keys, batch_size=batch_size, fs=16000, **options)
        actual_keys = [row["key"] for row in rows]
        if keys is None:
            assert len(set(actual_keys)) == 3
            assert all(key.startswith("rand_key_") for key in actual_keys)
        else:
            assert actual_keys == keys
        assert conversions == list(batch)
        for recorder, scalar in zip(recorders, expected):
            actual = received(recorder)
            assert len(actual) == len(batch)
            for (waveform, rate), (scalar_waveform, scalar_rate) in zip(actual, [*scalar, scalar[0]]):
                np.testing.assert_array_equal(waveform, scalar_waveform)
                assert rate == scalar_rate


@pytest.mark.parametrize("source_rate", [8000, 48000])
@pytest.mark.parametrize("vad", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_wav_bytes_with_source_rate_match_pcm(source_rate, vad, batch):
    pcm = np.arange(source_rate // 5, dtype="<i2").tobytes()
    wav = _wav_buffer(pcm, source_rate)
    expected = load_utils.load_audio_text_image_video(
        _expected(pcm), fs=16000, audio_fs=source_rate
    )
    wrapper = _wrapper(vad)
    wrapper.model = _LoadingModel()
    if vad:
        wrapper.vad_model = _LoadingModel(vad=True)
        wrapper.vad_model.segments = [[0, 200]]

    wrapper.generate(input=[wav, pcm] if batch else wav, fs=source_rate, batch_size=2)
    recorders = [wrapper.vad_model, wrapper.model] if vad else [wrapper.model]
    for recorder in recorders:
        samples = [sample for data, _ in recorder.calls for sample in data]
        assert len(samples) == (2 if batch else 1)
        for sample in samples:
            torch.testing.assert_close(sample, expected)


_PCM_8K = np.arange(800, dtype="<i2")  # 0.1 s


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "audio",
    [
        _PCM_8K.astype(np.float32) / 32768,
        torch.from_numpy(_PCM_8K.astype(np.float32) / 32768),
        _PCM_8K.tobytes(),
        _wav_buffer(_PCM_8K.tobytes(), 8000),
    ],
    ids=["array", "tensor", "PCM", "WAV"],
)
def test_glm_asr_reads_in_memory_audio_at_its_sample_rate(monkeypatch, tmp_path, audio, batch):
    transformers = MagicMock()
    processor = transformers.AutoProcessor.from_pretrained.return_value
    processor.batch_decode.return_value = ["text"]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    model = AutoModel(
        model="GLMASR",
        model_conf={},
        model_path=str(tmp_path),
        device="cpu",
        disable_update=True,
        disable_pbar=True,
    )

    model.generate(input=[audio, audio] if batch else audio, fs=8000)

    waveforms = [
        call.args[0][0]["content"][0]["url"]
        for call in processor.apply_chat_template.call_args_list
    ]
    # The processor reads arrays as 16 kHz audio.
    assert [(type(w), w.shape) for w in waveforms] == [(np.ndarray, (1600,))] * (1 + batch)


def test_generate_mixed_audio_batch(tmp_path):
    pcm = b"\x00\x20" * 500
    wav = _wav_buffer(pcm)
    path = tmp_path / "recording.wav"
    path.write_bytes(wav)
    wrapper = _wrapper()
    wrapper.model = _LoadingModel()
    rows = wrapper.generate(input=[path, _expected(pcm), wav], batch_size=2, data_type="sound")
    assert rows[0]["key"] == "recording"
    assert len({row["key"] for row in rows}) == 3
    for batch, _ in wrapper.model.calls:
        for waveform in batch:
            np.testing.assert_array_equal(waveform.numpy(), _expected(pcm))


def test_generate_preserves_non_audio_dispatch():
    wrapper = _wrapper()
    context = [b"context"]
    features = torch.zeros(1, 8, 8)
    waveform = np.zeros(500, dtype=np.float32)
    wrapper.generate(context, data_type="text")
    wrapper.generate([features], data_type="fbank")
    wrapper.generate(([waveform], context), data_type=("sound", "text"))
    text, fbank, multimodal = [data for data, _ in wrapper.model.calls]
    assert text == context
    assert fbank is features
    assert multimodal[0][0] is waveform
    assert multimodal[0][1] == context[0]


def test_multimodal_filelists_match_after_expansion(tmp_path):
    wav_scp = tmp_path / "wav.scp"
    text = tmp_path / "text.txt"
    wav_scp.write_text("a a.wav\nb b.wav\n", encoding="utf-8")
    text.write_text("a hello\n\n", encoding="utf-8")
    inputs = (str(wav_scp), str(text))
    wrapper = _wrapper()

    with pytest.raises(ValueError, match="same number of samples"):
        wrapper.generate(input=inputs, data_type=("sound", "text"))
    assert not wrapper.model.calls

    text.write_text("a hello\n\nb world\n", encoding="utf-8")
    rows = wrapper.generate(input=inputs, data_type=("sound", "text"), batch_size=2)
    assert [row["key"] for row in rows] == ["a", "b"]
    assert wrapper.model.calls[0][0] == [("a.wav", "hello"), ("b.wav", "world")]


@pytest.mark.parametrize("texts", [[], ["one", "two"]])
def test_multimodal_lists_reject_unpaired_samples(texts):
    with pytest.raises(ValueError, match="same number of samples"):
        prepare_data_iterator((["a.wav"], texts), data_type=("sound", "text"))


@pytest.mark.parametrize("data_type", [("sound",), ("sound", "text", "text")])
def test_multimodal_inputs_require_one_type_per_source(data_type):
    with pytest.raises(ValueError, match="data_type"):
        prepare_data_iterator((["a.wav"], ["hello"]), data_type=data_type)


@pytest.mark.parametrize("batch_size", [1, 2, 5])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_explicit_waveform_keys_follow_minibatches(batch_size, as_tensor):
    samples = [np.full(3200, i, dtype=np.float32) for i in range(5)]
    if as_tensor:
        samples = [torch.from_numpy(sample) for sample in samples]
    keys = list("ABCDE")
    wrapper = _wrapper()
    rows = wrapper.generate(input=samples, key=keys, batch_size=batch_size)
    assert [row["key"] for row in rows] == list("ABCDE")
    received = [audio for batch, _ in wrapper.model.calls for audio in batch]
    assert [audio[0] for audio in received] == list(range(5))


def test_explicit_keys_preserve_pcm_decoding():
    pcm = _ambiguous_pcm()
    keys, audio = prepare_data_iterator(
        (pcm, pcm), key=("a", "b"), input_format="pcm_s16le"
    )
    assert keys == ["a", "b"]
    for sample in audio:
        np.testing.assert_array_equal(sample, _expected(pcm))


def test_waveform_key_pairing_leaves_other_batches_alone(tmp_path):
    path = tmp_path / "first.wav"
    path.touch()
    assert prepare_data_iterator([str(path), str(path)], key=["a", "b"])[0] == ["first", "first"]
    audio = [np.zeros(3200), np.ones(3200)]
    for unmatched in (["session"], ["a", "b", "c"]):
        assert prepare_data_iterator(audio, key=unmatched)[0] == [unmatched, unmatched]
    features = torch.zeros(2, 8, 8)
    ids = ["a", "b"]
    keys, _ = prepare_data_iterator([features, features], data_type="fbank", key=ids)
    assert keys == [ids, ids]


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("input_kind", ["array", "pcm"])
def test_generate_batch_results_have_distinct_automatic_keys(batch_size, input_kind):
    arrays = [np.zeros(3200, np.float32), np.ones(3200, np.float32)]
    data = arrays if input_kind == "array" else [b"\x00\x00" * 3200, b"\x01\x00" * 3200]
    options = {} if input_kind == "array" else {"input_format": "pcm_s16le"}
    wrapper = _wrapper()
    results = wrapper.generate(input=data, batch_size=batch_size, **options)
    assert len(results) == 2
    assert len({result["key"]: result for result in results}) == 2
    samples = [sample for batch, _ in wrapper.model.calls for sample in batch]
    assert len(samples) == len(data)
    for original, sample in zip(data, samples):
        expected = original if input_kind == "array" else _expected(original)
        np.testing.assert_array_equal(sample, expected)


@pytest.mark.parametrize("vad", [False, True])
@pytest.mark.parametrize("at_construction", [False, True])
def test_generate_forwards_pcm_format_without_model_download(
    vad, at_construction, monkeypatch
):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    wrapper = _wrapper(vad, "pcm_s16le" if at_construction else None)
    options = {} if at_construction else {"input_format": "pcm_s16le"}
    data = _ambiguous_pcm()
    result = wrapper.generate(input=data, fs=16000, **options)
    recorder = wrapper.vad_model if vad else wrapper.model
    np.testing.assert_array_equal(recorder.calls[0][0][0], _expected(data))
    assert result[0]["text"] == ("" if vad else "ok")


def test_generate_pcm_flag_does_not_leak_to_next_call(monkeypatch):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    wrapper = _wrapper()
    data = _ambiguous_pcm()
    wrapper.generate(input=data, input_format="pcm_s16le")
    with pytest.raises(RuntimeError, match="container-formatted"):
        wrapper.generate(input=data)


def test_generate_vad_segments_reach_asr_with_same_samples(monkeypatch):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    wrapper = _wrapper(vad=True)
    wrapper.vad_model.segments = [[0, 200]]
    data = _ambiguous_pcm()
    result = wrapper.generate(input=data, input_format="pcm_s16le", fs=16000)
    assert result[0]["text"] == "ok"
    np.testing.assert_array_equal(wrapper.model.calls[0][0][0], _expected(data))


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("key", ["recording", ["recording"]])
def test_vad_keeps_the_recording_key_across_speech_segments(key, batched):
    wrapper = _wrapper(vad=True)
    wrapper.vad_model.segments = [[0, 100], [200, 300]]
    audio = np.ones(4800, dtype=np.float32)
    rows = wrapper.generate(input=[audio] if batched else audio, key=key)
    assert [(row["key"], row["text"]) for row in rows] == [("recording", "ok ok")]


def test_streaming_options_are_preserved(monkeypatch):
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    wrapper = _wrapper()
    wrapper.generate(
        input=_ambiguous_pcm(), input_format="pcm_s16le",
        fs=8000, cache={"marker": 7}, is_final=True, chunk_size=200,
    )
    samples, options = wrapper.model.calls[0]
    assert len(samples[0]) == 3200
    assert options["fs"] == 8000
    assert options["cache"] == {"marker": 7}
    assert options["is_final"] is True
    assert options["chunk_size"] == 200


@pytest.mark.parametrize("at_construction", [False, True])
def test_export_preparation_forwards_pcm_format(at_construction, monkeypatch):
    import importlib

    auto_module = importlib.import_module("funasr.auto.auto_model")
    monkeypatch.setattr(load_utils, "load_audio_text_image_video", _forbid_decode)
    wrapper = _wrapper(default_format="pcm_s16le" if at_construction else None)
    data = _ambiguous_pcm()

    def capture_export(model, data_in, **kwargs):
        np.testing.assert_array_equal(data_in[0], _expected(data))
        return "prepared"

    monkeypatch.setattr(auto_module.export_utils, "export", capture_export)
    options = {} if at_construction else {"input_format": "pcm_s16le"}
    assert wrapper.export(input=data, **options) == "prepared"


@pytest.mark.parametrize("source_rate", [8000, 48000])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("at_construction", [False, True])
@pytest.mark.parametrize("input_kind", ["array", "pcm"])
def test_vad_source_rates_are_not_reapplied_to_resampled_segments(
    source_rate, batch, at_construction, input_kind, monkeypatch
):
    count = source_rate // 5
    pcm = np.round(
        np.sin(2 * np.pi * 440 * np.arange(count) / source_rate) * 12000
    ).astype("<i2").tobytes()
    waveform = _expected(pcm)
    expected = load_utils.load_audio_text_image_video(
        waveform, fs=16000, audio_fs=source_rate
    )
    monkeypatch.setattr(load_utils, "_is_audio_container", _forbid_decode)
    wrapper = _wrapper(vad=True)
    wrapper.vad_model.segments = [[0, 200]]
    if at_construction:
        wrapper.kwargs["fs"] = source_rate
        wrapper._store_base_configs()
    options = {} if at_construction else {"fs": source_rate}
    if input_kind == "pcm":
        options["input_format"] = "pcm_s16le"
    value = pcm if input_kind == "pcm" else waveform
    results = wrapper.generate(input=[value, value] if batch else value, **options)
    assert len(results) == (2 if batch else 1)
    for _, vad_options in wrapper.vad_model.calls:
        assert vad_options["fs"] == source_rate
    for samples, asr_options in wrapper.model.calls:
        assert asr_options["fs"] == 16000
        np.testing.assert_allclose(samples[0], expected, atol=1e-6, rtol=0)
        loaded = load_utils.load_audio_text_image_video(
            samples[0], fs=16000, audio_fs=asr_options["fs"]
        )
        assert len(loaded) == 3200
        np.testing.assert_allclose(loaded, expected, atol=1e-6, rtol=0)


class _RecordingSpeaker(torch.nn.Module):
    """Use CAMPPlus preprocessing with a stand-in embedding network."""

    def __init__(self, **kwargs):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def inference(self, data_in, key, **kwargs):
        from funasr.models.campplus.model import CAMPPlus

        self.calls.append(kwargs)
        return CAMPPlus.inference(self, data_in, key=key, **kwargs)

    def forward(self, features):
        return torch.ones(features.shape[0], 4)


@pytest.mark.parametrize(
    "base_rate,call_rate,speaker_rate,source_rate",
    [
        (None, None, None, 16000),
        (8000, None, None, 8000),
        (None, 8000, None, 8000),
        (None, 48000, None, 48000),
        (8000, 48000, 8000, 48000),
        (48000, 8000, 48000, 8000),
        (16000, None, 48000, 16000),
    ],
)
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("input_kind", ["array", "pcm"])
def test_vad_speaker_uses_resampled_rate(
    base_rate, call_rate, speaker_rate, source_rate, batch, input_kind, monkeypatch
):
    from funasr.models.campplus import model as campplus_model

    feature_inputs = []

    def capture_features(audio):
        feature_inputs.extend(sample.numpy().copy() for sample in audio)
        return torch.zeros(len(audio), 20, 80), [20] * len(audio), [len(a) for a in audio]

    monkeypatch.setattr(campplus_model, "extract_feature", capture_features)
    wrapper = _wrapper(vad=True)
    wrapper.vad_model.segments = [[0, 200]]
    wrapper.spk_model = _RecordingSpeaker()
    wrapper.spk_kwargs = {"device": "cpu"}
    wrapper.kwargs["return_spk_res"] = False
    if base_rate is not None:
        wrapper.kwargs["fs"] = base_rate
    if speaker_rate is not None:
        wrapper.spk_kwargs["fs"] = speaker_rate
    wrapper._store_base_configs()

    pcm = np.round(
        np.sin(2 * np.pi * 440 * np.arange(source_rate // 5) / source_rate) * 12000
    ).astype("<i2").tobytes()
    waveform = _expected(pcm)
    resampled = load_utils.load_audio_text_image_video(
        waveform, fs=16000, audio_fs=source_rate
    )
    # sv_chunk pads the already-resampled 200 ms segment to 1.5 seconds.
    expected = np.pad(resampled, (0, 24000 - len(resampled)))
    options = {} if call_rate is None else {"fs": call_rate}
    if input_kind == "pcm":
        options["input_format"] = "pcm_s16le"
    value = pcm if input_kind == "pcm" else waveform
    results = wrapper.generate(input=[value, value] if batch else value, **options)
    assert len(results) == (2 if batch else 1)
    assert len(feature_inputs) == len(results)
    for audio in feature_inputs:
        assert len(audio) == 24000
        np.testing.assert_allclose(audio, expected, atol=1e-6, rtol=0)
    for _, vad_options in wrapper.vad_model.calls:
        assert vad_options["fs"] == source_rate
    for _, asr_options in wrapper.model.calls:
        assert asr_options["fs"] == 16000
    for speaker_options in wrapper.spk_model.calls:
        assert speaker_options.get("fs", 16000) == 16000
    assert wrapper._base_kwargs_map["kwargs"].get("fs") == base_rate
    assert wrapper._base_kwargs_map["spk_kwargs"].get("fs") == speaker_rate

    # A subsequent call without an override must use the constructor source rate.
    feature_inputs.clear()
    next_rate = base_rate or 16000
    wrapper.generate(input=np.zeros(next_rate // 5, dtype=np.float32))
    assert wrapper.vad_model.calls[-1][1]["fs"] == next_rate
    assert wrapper.model.calls[-1][1]["fs"] == 16000
    assert wrapper.spk_model.calls[-1].get("fs", 16000) == 16000
    assert len(feature_inputs[0]) == 24000


def test_speaker_rate_override_preserves_caller_config(monkeypatch):
    import copy
    import importlib

    from funasr.register import tables

    auto_module = importlib.import_module("funasr.auto.auto_model")

    class ConfiguredModel(_RecordingModel):
        def __init__(self, model, **kwargs):
            super().__init__(vad=model == "rate-test-vad")
            self.segments = [[0, 200]]

    monkeypatch.setitem(tables.model_classes, "rate-test-asr", ConfiguredModel)
    monkeypatch.setitem(tables.model_classes, "rate-test-vad", ConfiguredModel)
    monkeypatch.setitem(tables.model_classes, "rate-test-speaker", _RecordingSpeaker)
    monkeypatch.setitem(
        tables.frontend_classes, "rate-test-frontend", lambda **kw: SimpleNamespace(fs=16000)
    )
    monkeypatch.setattr(
        auto_module, "ClusterBackend", lambda **kw: torch.nn.Identity(), raising=False
    )
    monkeypatch.setattr(auto_module, "download_model", _forbid_decode)
    caller_config = {"model_conf": {}, "device": "cpu", "fs": 48000}
    original = copy.deepcopy(caller_config)
    wrapper = AutoModel(
        model="rate-test-asr", model_conf={}, frontend="rate-test-frontend",
        vad_model="rate-test-vad", vad_kwargs={"model_conf": {}},
        spk_model="rate-test-speaker", spk_kwargs=caller_config,
        fs=48000, device="cpu", ncpu=torch.get_num_threads(),
        disable_update=True, disable_pbar=True, return_spk_res=False,
    )
    for rate in (8000, 48000):
        options = {"fs": rate} if rate == 8000 else {}
        wrapper.generate(input=np.zeros(rate // 5, dtype=np.float32), **options)
        assert wrapper.vad_model.calls[-1][1]["fs"] == rate
        assert wrapper.spk_model.calls[-1]["fs"] == 16000
        assert caller_config == original
        assert wrapper._base_kwargs_map["spk_kwargs"]["fs"] == 48000


@pytest.mark.parametrize("source_fs,frontend_fs", [
    (8000, 8000), (16000, 8000), (48000, 16000), (16000, 22050), (24000, 24000),
])
def test_vad_crop_and_speaker_padding_use_asr_frontend_rate(source_fs, frontend_fs):
    class Speaker(_RecordingModel):
        def inference(self, data_in, key, **kwargs):
            self.calls.append((data_in, kwargs))
            return [{"key": k, "spk_embedding": torch.ones(1, 4)} for k in key], {}

    wrapper = _wrapper(vad=True)
    wrapper.kwargs.update(frontend=SimpleNamespace(fs=frontend_fs), return_spk_res=False)
    wrapper.vad_model.segments = [[121, 375]]
    wrapper.spk_model = Speaker()
    wrapper.spk_kwargs = {"device": "cpu"}
    wrapper._store_base_configs()
    audio = np.linspace(-0.75, 0.75, source_fs, dtype=np.float32)
    resampled = load_utils.load_audio_text_image_video(audio, fs=frontend_fs, audio_fs=source_fs)
    expected = np.asarray(resampled)[121 * frontend_fs // 1000 : 375 * frontend_fs // 1000]

    result = wrapper.generate(input=audio, fs=source_fs)
    assert len(result) == 1
    (asr_clips, asr_kwargs), = wrapper.model.calls
    (speaker_clips, speaker_kwargs), = wrapper.spk_model.calls
    assert asr_kwargs["fs"] == speaker_kwargs["fs"] == frontend_fs
    np.testing.assert_array_equal(asr_clips[0], expected)
    padded = np.pad(expected, (0, 3 * frontend_fs // 2 - len(expected)))
    np.testing.assert_array_equal(speaker_clips[0], padded)


def test_vad_audio_slice_default_rate_and_eof_lengths():
    from funasr.utils.vad_utils import slice_padding_audio_samples

    audio = np.arange(16000, dtype=np.float32)
    clips, lengths = slice_padding_audio_samples(audio, len(audio), [([900, 1100], 0), ([1200, 1300], 1)])
    np.testing.assert_array_equal(clips[0], audio[14400:])
    assert lengths == [len(clips[0]), len(clips[1])] == [1600, 0]


@pytest.mark.parametrize("vad_name, sizes", [("FsmnVADStreaming", [1, 1, 1]), ("other", [2, 1])])
def test_vad_respects_recording_batch_support(vad_name, sizes):
    wrapper = _wrapper(vad=True)
    wrapper.vad_kwargs["model"] = vad_name
    wrapper._store_base_configs()
    wrapper.vad_model.segments = [[0, 100]]
    audio = [np.ones(1600, dtype=np.float32) for _ in range(3)]
    rows = wrapper.generate(input=audio, key=["a", "b", "c"], batch_size=2)
    assert [len(data) for data, _ in wrapper.vad_model.calls] == sizes
    assert [row["key"] for row in rows] == ["a", "b", "c"]
