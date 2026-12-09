import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from funasr.models.qwen3_asr import model as qwen3_model


@pytest.fixture
def recorded_kwargs(monkeypatch):
    calls = []

    class FakeQwen3ASRModel:
        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            calls.append(kwargs)
            return cls()

    monkeypatch.setattr(qwen3_model, "_check_qwen3_asr_dependencies", lambda: None)
    monkeypatch.setitem(
        sys.modules, "qwen_asr", types.SimpleNamespace(Qwen3ASRModel=FakeQwen3ASRModel)
    )
    return calls


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_qwen3_asr_forwards_attn_implementation(recorded_kwargs, tmp_path, implementation):
    # Use a local config known to Transformers; only the qwen-asr loader is recorded.
    (tmp_path / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    qwen3_model.Qwen3ASR(model=str(tmp_path), device="cpu", attn_implementation=implementation)

    assert recorded_kwargs[0]["attn_implementation"] == implementation
    assert recorded_kwargs[0]["config"].model_type == "bert"


def test_qwen3_asr_omits_attn_implementation_by_default(recorded_kwargs, tmp_path):
    qwen3_model.Qwen3ASR(model=str(tmp_path), device="cpu")

    assert "attn_implementation" not in recorded_kwargs[0]
    assert "config" not in recorded_kwargs[0]
