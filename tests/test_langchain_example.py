"""Exercise the LangChain example with real tools and a small in-memory ASR stub."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("langchain_core")

from examples.langchain.search_audio import FunASRLoader, main, make_search_tool


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "team call.wav"
    sf.write(path, np.zeros((8000, 2)), 8000)
    return path


def test_search_uses_only_the_selected_transcript(audio):
    model = Mock()
    model.generate.return_value = [
        {
            "sentence_info": [
                {"start": 10, "end": 75, "text": " "},
                {"start": 75, "end": 300, "text": " Gold "},
                {"start": 380, "end": 990, "text": "开放时间"},
            ]
        }
    ]
    search = make_search_tool(FunASRLoader(audio, model).lazy_load())
    assert set(search.args) == {"query"}
    assert search.invoke({"query": " GoLD "}) == [
        {"text": "Gold", "source": audio.name, "start_ms": 75, "end_ms": 300}
    ]
    assert search.invoke({"query": "开放"}) == [
        {"text": "开放时间", "source": audio.name, "start_ms": 380, "end_ms": 990}
    ]
    assert search.invoke({"query": " "}) == []
    assert search.invoke({"query": ".*"}) == []
    model.generate.assert_called_once()
    kwargs = model.generate.call_args.kwargs
    assert kwargs["sentence_timestamp"] == "vad"
    assert kwargs["fs"] == 8000
    assert kwargs["input"].shape == (8000,)


def test_silence_and_missing_alignment(audio):
    model = Mock()
    model.generate.side_effect = [[{"text": ""}], [{"text": "No timing data"}]]
    loader = FunASRLoader(audio, model)
    assert loader.load() == []
    with pytest.raises(ValueError, match="fsmn-vad"):
        loader.load()


def test_default_demo_limits_matches(audio, monkeypatch, capsys):
    demo = audio.parent / "example"
    demo.mkdir()
    # The CLI checks the filename. Use PCM here to keep the test independent of MP3 codecs.
    (demo / "en.mp3").write_bytes(audio.read_bytes())
    model = Mock(model_path=audio.parent)
    model.generate.return_value = [
        {"sentence_info": [{"text": "gold", "start": n, "end": n + 1} for n in range(6)]}
    ]
    factory = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=factory))
    monkeypatch.setattr(sys, "argv", ["search_audio.py", "--query", "gold"])
    main()
    assert factory.call_args.kwargs["device"] == "cpu"
    assert factory.call_args.kwargs["vad_model"] == "fsmn-vad"
    assert capsys.readouterr().out.splitlines() == [
        f"en.mp3 [{n}–{n + 1} ms] gold" for n in range(5)
    ]

    monkeypatch.setattr(sys, "argv", ["search_audio.py", "--query", "silver"])
    main()
    assert "Omit --query" in capsys.readouterr().out


def test_url_is_rejected_before_loading_weights(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["search_audio.py", "--audio", "https://example.org/a.wav"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
