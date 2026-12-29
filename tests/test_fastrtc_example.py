"""Run the actual FastRTC handler with deterministic VAD and no model downloads."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("fastrtc")
from fastrtc import AdditionalOutputs, AlgoOptions


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/fastrtc")
    )
    model = Mock()
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=model))
    # Keep the standalone scripts and their optional dependencies local to this test.
    for name in ("app", "jev"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import app
    import jev

    try:
        yield app, jev, model.return_value
    finally:
        sys.modules.pop("app", None)
        sys.modules.pop("jev", None)


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_caption(demo, rate, dtype):
    app, _, model = demo
    model.generate.return_value = [
        {"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好。"}
    ]
    signal = np.full((2, rate), 16384 if dtype == np.int16 else 0.5, dtype=dtype)
    signal[1] = 0
    assert app.SenseVoiceSTT().stt((rate, signal)) == "你好。"
    samples = model.generate.call_args.kwargs["input"]
    assert samples.shape == (16000,) and samples.dtype == np.float32
    np.testing.assert_allclose(samples[100:-100], 0.25, atol=0.001)


def test_empty_and_invalid(demo):
    app, _, model = demo
    stt = app.SenseVoiceSTT()
    assert stt.stt((16000, np.empty(0, np.int16))) == ""
    for frame in [(0, np.zeros(1)), (16000, np.array([np.nan], np.float32))]:
        with pytest.raises(ValueError):
            stt.stt(frame)
    model.generate.assert_not_called()
    model.generate.side_effect = [[], [{"text": "<|nospeech|><|BGM|>"}]]
    assert stt.stt((16000, np.ones(16000, np.int16))) == ""
    assert stt.stt((16000, np.ones((1, 16000), np.float32))) == ""


def session(jev, scorer, limit=30):
    vad = SimpleNamespace(
        vad=lambda frame, options: (0.4 if frame[1].any() else 0.0, [])
    )

    def echo(audio):
        yield AdditionalOutputs(audio[1].size)

    instance = jev.WaitForTurn(
        echo,
        model=vad,
        input_sample_rate=16000,
        algo_options=AlgoOptions(max_continuous_speech_s=limit),
        complete=scorer,
    ).copy()
    instance.send_message_sync = Mock()
    instance._clear_queue = Mock()  # Normally supplied by the WebRTC audio track.
    return instance


def feed(handler, speech):
    for _ in range(30):
        handler.receive((16000, np.full((1, 320), int(speech), dtype=np.int16)))
    return handler.event.is_set()


def test_resume_keeps_first_phrase(demo):
    _, jev, _ = demo
    scorer = Mock(side_effect=[False, True])
    handler = session(jev, scorer)
    for speech in (True, False, False, True):
        assert not feed(handler, speech)
    assert feed(handler, False)
    assert handler.emit().args == (5 * 9600,)
    assert scorer.call_count == 2


def test_timeout_and_session_isolation(demo):
    _, jev, _ = demo
    scorer = Mock(return_value=False)
    handler = session(jev, scorer)
    assert not feed(handler, True)
    assert not feed(handler, False)
    other = handler.copy()
    assert isinstance(other, jev.WaitForTurn)
    assert other.state.stream is None and other.remaining == 0
    assert not feed(handler, False)
    assert feed(handler, False)
    scorer.assert_called_once()
    handler.reset()
    assert not feed(handler, True)
    assert not feed(handler, False)
    handler.reset()
    assert handler.remaining == 0


def test_force_cut_and_context_length(demo):
    _, jev, _ = demo
    scorer = Mock(return_value=True)
    handler = session(jev, scorer, limit=1.2)
    assert not feed(handler, True)
    assert feed(handler, False)
    scorer.assert_not_called()
    handler = session(jev, scorer)
    for _ in range(15):
        assert not feed(handler, True)
    assert feed(handler, False)
    assert scorer.call_args.args[0].size == 8 * 16000
    assert handler.emit().args == (16 * 9600,)
