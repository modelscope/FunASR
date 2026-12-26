"""Check the public Nano demo without downloading model weights."""

import runpy
from pathlib import Path
from unittest.mock import Mock

import funasr


def test_demo_uses_builtin_nano_and_preserves_vad_segments(monkeypatch, capsys):
    demo = (
        Path(__file__).resolve().parents[1]
        / "examples/industrial_data_pretraining/fun_asr_nano/demo1.py"
    )
    factory = Mock()
    monkeypatch.setattr(funasr, "AutoModel", factory)
    model = factory.return_value
    model.model_path = "local-nano"
    model.generate.side_effect = [
        [{"text": "short"}],
        [
            {
                "text": "first second",
                "sentence_info": [
                    {"start": 120, "end": 910, "text": "first"},
                    {"start": 3200, "end": 4030, "text": "second"},
                ],
            }
        ],
    ]

    runpy.run_path(str(demo), run_name="__main__")

    for call in factory.call_args_list:
        assert not call.kwargs.get("trust_remote_code")
        assert not call.kwargs.get("remote_code")
    assert factory.call_args.kwargs["vad_model"] == "fsmn-vad"
    options = model.generate.call_args.kwargs
    assert options.get("merge_vad", False) is False
    assert options["sentence_timestamp"] == "vad"
    output = capsys.readouterr().out
    assert "120" in output and "910" in output and "first" in output
    assert "3200" in output and "4030" in output and "second" in output
