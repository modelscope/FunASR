"""llm_conf.sdpa_backends / llm_conf.torch_compile on both copies of FunASRNano (the package
class and the recipe's model.py, imported by path). CPU-only, no weights: tiny stand-ins."""

import importlib.util
import os
import re
import sys
import types
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from funasr.auto.auto_model import prepare_data_iterator
from funasr.models.fun_asr_nano import model as funasr_model
from funasr.register import tables

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE_DIR = os.path.join(REPO, "examples", "industrial_data_pretraining", "fun_asr_nano")


class _TinyDecoder(nn.Module):
    """Stands in for the HF decoder stack (``llm.model``); records every eager call."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.eager_calls = []

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if not torch.compiler.is_compiling():
            cudnn = torch.backends.cuda.cudnn_sdp_enabled()
            self.eager_calls.append({"batch": int(inputs_embeds.shape[0]), "cudnn": cudnn})
        return self.proj(inputs_embeds)


class _TinyLLM(nn.Module):
    def __init__(self, dim=8, vocab=16):
        super().__init__()
        self.model, self.embed = _TinyDecoder(dim), nn.Embedding(vocab, dim)

    def get_input_embeddings(self):
        return self.embed


class _TinyEncoder(nn.Module):
    def __init__(self, input_size=80, **kwargs):
        super().__init__()
        self.lin = nn.Linear(input_size, 4)

    def output_size(self):
        return 4


class _TinyAdaptor(nn.Module):
    def __init__(self, encoder_dim=4, llm_dim=8, **kwargs):
        super().__init__()
        self.lin = nn.Linear(encoder_dim, llm_dim)


def _load_recipe_model():
    previous = tables.model_classes.get("FunASRNano")
    if RECIPE_DIR not in sys.path:
        sys.path.insert(0, RECIPE_DIR)  # the recipe imports ``ctc`` and ``tools.utils`` bare
    path = os.path.join(RECIPE_DIR, "model.py")
    spec = importlib.util.spec_from_file_location("fun_asr_nano_recipe_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # tables.register() calls inspect.getfile on the class
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        sys.modules.pop(spec.name, None)
        pytest.skip(f"recipe model.py not importable here: {exc}")
    finally:
        tables.model_classes["FunASRNano"] = previous  # the package class, registered at import
    return module.FunASRNano


@pytest.fixture(scope="module", params=["funasr", "recipe"])
def model_class(request):
    return funasr_model.FunASRNano if request.param == "funasr" else _load_recipe_model()


@pytest.mark.parametrize("options", [{}, {"fs": 16000}, {"fs": 48000, "audio_fs": 48000}])
@pytest.mark.parametrize("fail", [False, True])
def test_audio_loading(model_class, monkeypatch, options, fail):
    module = sys.modules[model_class.__module__]
    error = OSError("Cannot decode audio")
    loader = Mock(side_effect=error) if fail else Mock(return_value=torch.zeros(160))
    extract = Mock(return_value=(torch.zeros(1, 4, 80), torch.tensor([4])))
    monkeypatch.setattr(module, "load_audio_text_image_video", loader)
    monkeypatch.setattr(module, "extract_fbank", extract)
    args = (
        types.SimpleNamespace(use_low_frame_rate=False),
        {"system": [""], "user": ["<|startofspeech|>!sample.wav<|endofspeech|>"], "assistant": [""]},
        types.SimpleNamespace(encode=lambda text: [1]),
        types.SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
    )
    if fail:
        with pytest.raises(OSError) as caught:
            model_class.data_load_speech(*args, meta_data={}, **options)
        assert caught.value is error
        extract.assert_not_called()
    else:
        output = model_class.data_load_speech(*args, meta_data={}, **options)
        assert output["speech"].shape == (1, 4, 80)
    source_fs = options.get("fs", 16000)
    loader.assert_called_once_with("sample.wav", **{"audio_fs": source_fs, **options, "fs": 16000})


@pytest.mark.parametrize(
    "options, samples", [({}, 800), ({"fs": 8000}, 1600), ({"fs": 48000, "audio_fs": 8000}, 1600)]
)
def test_audio_tensor_is_resampled_from_its_sample_rate(
    model_class, monkeypatch, options, samples
):
    module = sys.modules[model_class.__module__]
    extract = Mock(return_value=(torch.zeros(1, 4, 80), torch.tensor([4])))
    monkeypatch.setattr(module, "extract_fbank", extract)
    user = ("<|startofspeech|>!!<|endofspeech|>", torch.zeros(800))

    model_class.data_load_speech(
        types.SimpleNamespace(use_low_frame_rate=False),
        {"system": [""], "user": [user], "assistant": [""]},
        types.SimpleNamespace(encode=lambda text: [1]),
        types.SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
        meta_data={},
        **options,
    )

    assert extract.call_args.args[0].shape == (samples,)


@pytest.fixture
def build(monkeypatch, model_class):
    """``build(llm_conf) -> FunASRNano`` on the CPU, with the transformers loaders stubbed."""
    fake = types.ModuleType("transformers")
    fake.AutoConfig = types.SimpleNamespace(from_pretrained=lambda path, **kw: {})
    fake.AutoModelForCausalLM = types.SimpleNamespace(from_config=lambda config, **kw: _TinyLLM())
    monkeypatch.setattr(funasr_model, "AutoConfig", fake.AutoConfig)  # bound at import time
    monkeypatch.setattr(funasr_model, "AutoModelForCausalLM", fake.AutoModelForCausalLM)
    monkeypatch.setitem(sys.modules, "transformers", fake)  # the recipe imports in __init__
    monkeypatch.setitem(tables.encoder_classes, "TinyEnc", _TinyEncoder)
    monkeypatch.setitem(tables.adaptor_classes, "TinyAdp", _TinyAdaptor)
    kw = dict(audio_encoder="TinyEnc", audio_adaptor="TinyAdp", llm="tiny")
    return lambda c: model_class(audio_encoder_conf={}, audio_adaptor_conf={}, llm_conf=c, **kw)


def _run(model, batch):
    device = next(model.llm.parameters()).device
    return model.llm.model.forward(inputs_embeds=torch.zeros(batch, 3, 8, device=device))


def test_default_leaves_sdpa_flag_and_forward_alone(build):
    flag = torch.backends.cuda.cudnn_sdp_enabled()
    model = build({})
    assert torch.backends.cuda.cudnn_sdp_enabled() == flag
    assert "forward" not in model.llm.model.__dict__  # still the class method
    _run(model, 2)
    assert model.llm.model.eager_calls[-1]["cudnn"] == flag


def test_sdpa_backends_disable_cudnn_only_inside_forward(build):
    flag = torch.backends.cuda.cudnn_sdp_enabled()
    model = build({"sdpa_backends": ["flash", "efficient", "math"]})
    assert torch.backends.cuda.cudnn_sdp_enabled() == flag  # construction changed nothing
    _run(model, 2)
    assert model.llm.model.eager_calls[-1]["cudnn"] is False
    assert torch.backends.cuda.cudnn_sdp_enabled() == flag  # restored on return


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_torch_compile_wraps_cuda_llm_and_keeps_batch_one_eager(build):
    model = build({"torch_compile": True}).cuda()  # built on the CPU and moved, as the trainer does
    decoder = model.llm.model
    assert "forward" in decoder.__dict__
    _run(model, 1)
    assert [c["batch"] for c in decoder.eager_calls] == [1]
    out = _run(model, 2)  # compiled: the stand-in does not record under Dynamo
    assert [c["batch"] for c in decoder.eager_calls] == [1]
    torch.testing.assert_close(out, decoder.proj(torch.zeros(2, 3, 8, device=out.device)))


def test_torch_compile_keeps_cpu_decoder_eager(build):
    model = build({"torch_compile": True})
    _run(model, 1)
    _run(model, 4)
    assert [c["batch"] for c in model.llm.model.eager_calls] == [1, 4]


def test_recipe_declares_the_torch_floor_its_options_need():
    """sdpa_backends goes through torch.nn.attention, absent before torch 2.3; if a recipe
    turns it on, the example's requirements.txt has to say so."""
    for recipe in ("finetune.sh", "lora_finetune.sh"):
        path = os.path.join(RECIPE_DIR, recipe)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            if "llm_conf.sdpa_backends" not in f.read():
                continue
        with open(os.path.join(RECIPE_DIR, "requirements.txt")) as f:
            declared = re.search(r"^torch>=(\d+)\.(\d+)", f.read(), re.M)
        assert declared, f"{recipe} sets sdpa_backends but requirements.txt pins no torch floor"
        floor = (int(declared.group(1)), int(declared.group(2)))
        assert floor >= (2, 3), f"{recipe} sets sdpa_backends; torch floor is {floor}, needs >= 2.3"


@pytest.mark.parametrize(
    "audio",
    [
        torch.full((800,), 0.5),
        np.full(800, 0.5, dtype=np.float32),
        np.full(800, 0.5),  # float64, as soundfile reads audio
        np.full(800, 16384, dtype=np.int16),
        np.full((2, 800), 0.5, dtype=np.float32),
        np.full(800, 16384, dtype="<i2").tobytes(),
    ],
    ids=["tensor", "float32", "float64", "int16", "stereo", "pcm-bytes"],
)
def test_inference_reads_waveforms(model_class, monkeypatch, audio):
    module = sys.modules[model_class.__module__]
    extract = Mock(return_value=(torch.zeros(1, 4, 80), torch.tensor([4])))
    monkeypatch.setattr(module, "extract_fbank", extract)
    _, data_list = prepare_data_iterator(audio, input_format="pcm_s16le")

    [messages] = [model_class.generate_chatml(None, "", data) for data in data_list]
    model_class.data_load_speech(
        types.SimpleNamespace(use_low_frame_rate=False),
        model_class.data_template(None, messages),
        types.SimpleNamespace(encode=lambda text: [1]),
        types.SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
        meta_data={},
    )

    speech = extract.call_args.args[0]
    assert speech.shape == (800,)
    assert torch.all(speech == 0.5)


@pytest.mark.parametrize("name", ["!sample.wav", "!"])
def test_leading_bang_is_a_filename_without_attached_audio(model_class, monkeypatch, name):
    module = sys.modules[model_class.__module__]
    loader = Mock(return_value=torch.zeros(160))
    monkeypatch.setattr(module, "load_audio_text_image_video", loader)
    monkeypatch.setattr(
        module, "extract_fbank", Mock(return_value=(torch.zeros(1, 4, 80), torch.tensor([4])))
    )
    messages = model_class.generate_chatml(None, "", name)
    model_class.data_load_speech(
        types.SimpleNamespace(use_low_frame_rate=False),
        model_class.data_template(None, messages),
        types.SimpleNamespace(encode=lambda text: [1]),
        types.SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
        meta_data={},
    )
    assert loader.call_args.args[0] == name
