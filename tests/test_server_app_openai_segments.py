import asyncio
import importlib.util
import io
import sys
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_PATH = REPO_ROOT / "funasr" / "bin" / "_server_app.py"
SERVER_CLI_PATH = REPO_ROOT / "funasr" / "bin" / "server.py"


class PlainTextResponseStub:
    def __init__(self, content=None, media_type=None):
        self.content = content
        self.media_type = media_type


def load_server_app(monkeypatch):
    # Package discovery imports _server_app. Do it before installing the FastAPI stubs.
    import funasr  # noqa: F401

    class DummyFastAPI:
        def __init__(self, *args, **kwargs):
            self.state = types.SimpleNamespace()
            self.routes = {}
            self.metadata = kwargs
            self.middleware = []

        def add_middleware(self, middleware_class, **kwargs):
            self.middleware.append((middleware_class, kwargs))

        def post(self, path, *args, **kwargs):
            def decorator(func):
                self.routes[("POST", path)] = func
                return func

            return decorator

        def get(self, path, *args, **kwargs):
            def decorator(func):
                self.routes[("GET", path)] = func
                return func

            return decorator

    fastapi_stub = types.ModuleType("fastapi")
    fastapi_stub.FastAPI = DummyFastAPI
    fastapi_stub.UploadFile = object
    fastapi_stub.Request = object
    fastapi_stub.File = lambda *args, **kwargs: None
    fastapi_stub.Form = lambda *args, **kwargs: None
    fastapi_stub.HTTPException = Exception
    fastapi_stub.__path__ = []

    middleware_stub = types.ModuleType("fastapi.middleware")
    middleware_stub.__path__ = []

    cors_stub = types.ModuleType("fastapi.middleware.cors")

    class DummyCORSMiddleware:
        pass

    cors_stub.CORSMiddleware = DummyCORSMiddleware

    responses_stub = types.ModuleType("fastapi.responses")
    responses_stub.JSONResponse = lambda content=None: content
    responses_stub.PlainTextResponse = PlainTextResponseStub

    monkeypatch.setitem(sys.modules, "fastapi", fastapi_stub)
    monkeypatch.setitem(sys.modules, "fastapi.middleware", middleware_stub)
    monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", cors_stub)
    monkeypatch.setitem(sys.modules, "fastapi.responses", responses_stub)

    module_name = "funasr_server_app_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_server_cli():
    module_name = "funasr_server_cli_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, SERVER_CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def install_dummy_funasr(
    monkeypatch,
    fail_once_for_models=(),
    generated_text="transcript",
    generated_result=None,
):
    remaining_failures = {model: 1 for model in fail_once_for_models}

    class DummyAutoModel:
        instances = []
        attempts = []
        generate_calls = []

        def __init__(self, **kwargs):
            self.__class__.attempts.append(kwargs)
            model = kwargs.get("model")
            if remaining_failures.get(model, 0):
                remaining_failures[model] -= 1
                raise RuntimeError(f"{model} unavailable")
            self.kwargs = kwargs
            self.__class__.instances.append(kwargs)

        def generate(self, **kwargs):
            self.__class__.generate_calls.append(kwargs)
            if self.kwargs.get("model") == "fsmn-vad":
                return [{"value": [[0, 1000]]}]
            if generated_result is not None:
                return [generated_result.copy()]
            return [{"text": generated_text}]

    funasr_stub = types.ModuleType("funasr")
    funasr_stub.AutoModel = DummyAutoModel
    monkeypatch.setitem(sys.modules, "funasr", funasr_stub)
    return DummyAutoModel


def install_dummy_vllm(monkeypatch, raise_on_load=False):
    class DummyVLLM:
        calls = []

        @classmethod
        def from_pretrained(cls, **kwargs):
            cls.calls.append(kwargs)
            if raise_on_load:
                raise RuntimeError("vllm unavailable")
            return cls()

        def generate(self, inputs, **kwargs):
            return [{"text": "transcript"} for _ in inputs]

    monkeypatch.setitem(sys.modules, "funasr.models", types.ModuleType("funasr.models"))
    monkeypatch.setitem(
        sys.modules, "funasr.models.fun_asr_nano", types.ModuleType("funasr.models.fun_asr_nano")
    )
    vllm_module = types.ModuleType("funasr.models.fun_asr_nano.inference_vllm")
    vllm_module.FunASRNanoVLLM = DummyVLLM
    monkeypatch.setitem(sys.modules, "funasr.models.fun_asr_nano.inference_vllm", vllm_module)
    return DummyVLLM


class DummyUpload:
    filename = "audio.wav"

    async def read(self):
        return b"not-a-real-wave-file"


def transcribe_nano(app, response_format="json"):
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]
    return asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="fun-asr-nano",
            language=None,
            response_format=response_format,
            spk=False,
        )
    )


def test_fallback_segments_split_long_fun_asr_server_text(monkeypatch):
    module = load_server_app(monkeypatch)
    text = (
        "i believe that this nation should commit itself to achieving the goal before this decade is out "
        "of landing a man on the moon and returning him safely to the earth "
        "no single space project in this period will be more impressive to mankind "
        "or more important for the long range exploration of space"
    )

    segments = module.build_openai_fallback_segments(text, duration=21.0)

    assert len(segments) > 1
    assert segments[0]["start"] == 0.0
    assert segments[-1]["end"] == 21.0
    assert all(segment["end"] >= segment["start"] for segment in segments)
    assert all(len(segment["text"]) <= 80 for segment in segments)
    assert " ".join(segment["text"] for segment in segments) == text


def test_fallback_segments_keep_short_text_single_cue(monkeypatch):
    module = load_server_app(monkeypatch)

    assert module.build_openai_fallback_segments("hello", duration=1.25) == [
        {"start": 0.0, "end": 1.25, "text": "hello"}
    ]


@pytest.mark.parametrize("duration", [0.0, -1.0])
def test_fallback_segments_keep_full_text_without_duration(monkeypatch, duration):
    module = load_server_app(monkeypatch)
    text = "It has been a day and an hour already. " * 4 + "Get to work."

    assert module.build_openai_fallback_segments(text, duration) == [
        {"start": 0.0, "end": 0.0, "text": text}
    ]


def test_extract_language_from_sensevoice_text(monkeypatch):
    module = load_server_app(monkeypatch)

    assert module.extract_language_from_asr_text("<|en|><|NEUTRAL|><|Speech|>hello") == "en"
    assert module.extract_language_from_asr_text("<|yue|> nei hou") == "yue"
    assert module.extract_language_from_asr_text("plain transcript") is None


def test_resolve_transcription_language_prefers_request_then_detection(monkeypatch):
    module = load_server_app(monkeypatch)

    assert module.resolve_transcription_language("ja", {"language": "en"}) == "ja"
    assert module.resolve_transcription_language("auto", {"language": "en"}) == "en"
    assert module.resolve_transcription_language(None, {"language": "ko"}) == "ko"
    assert module.resolve_transcription_language(None, {}) == "unknown"


def test_resolve_transcription_language_does_not_default_to_chinese(monkeypatch):
    module = load_server_app(monkeypatch)

    assert module.resolve_transcription_language(None, {}) != "zh"


def test_verbose_json_reports_sensevoice_detected_language(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(
        monkeypatch,
        generated_text="<|en|><|NEUTRAL|><|Speech|>hello",
    )
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    response = asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="sensevoice",
            language=None,
            response_format="verbose_json",
            spk=False,
        )
    )

    assert response["language"] == "en"
    assert response["text"] == "hello"
    assert response["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.25, "text": "hello", "words": []}
    ]


def sensevoice_request(monkeypatch, result):
    module = load_server_app(monkeypatch)
    models = install_dummy_funasr(monkeypatch, generated_result=result)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=5.0))
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    def request(response_format="verbose_json", **options):
        return asyncio.run(transcribe(
            file=DummyUpload(), model="whisper-1", language=None, spk=False,
            response_format=response_format, **options,
        ))

    return request, models.generate_calls


def test_sensevoice_word_timings_preserve_vad_offsets_and_request_scope(monkeypatch):
    result = {
        "text": "<|zh|>你好 <|en|>hi",
        "words": ["你", "好", "hi"],
        "timestamp": [[120, 180], [240, 300], [4000, 4220]],
        "sentence_info": [
            {"text": "你好", "start": 120, "end": 300, "timestamp": [[120, 180], [240, 300]]},
            {"text": "hi", "start": 4000, "end": 4220, "timestamp": [[4000, 4220]], "spk": 1},
        ],
    }
    request, calls = sensevoice_request(monkeypatch, result)
    expected = [
        {"word": "你", "start": 0.12, "end": 0.18},
        {"word": "好", "start": 0.24, "end": 0.30},
        {"word": "hi", "start": 4.0, "end": 4.22},
    ]
    response = request(timestamp_granularities_array=["word"])
    assert calls[-1]["sentence_timestamp"] == "vad" and calls[-1]["output_timestamp"]
    assert response["words"] == expected and "segments" not in response

    response = request(timestamp_granularities=["segment", "word"])
    assert response["words"] == expected
    first, last = response["segments"]
    assert first["words"] == expected[:2]
    assert last["words"] == expected[2:] and last["speaker"] == 1

    response = request(timestamp_granularities=["segment"])
    assert calls[-1]["sentence_timestamp"] == "vad"
    assert not calls[-1].get("output_timestamp")
    assert "words" not in response and all(s["words"] == [] for s in response["segments"])
    assert request("json", timestamp_granularities=["word"]) == {"text": "你好 hi"}
    assert "sentence_timestamp" not in calls[-1] and "output_timestamp" not in calls[-1]


def test_sensevoice_word_timings_allow_silence(monkeypatch):
    request, _ = sensevoice_request(monkeypatch, {"text": "<|nospeech|>", "timestamp": []})
    response = request(timestamp_granularities=["word"])
    assert response["words"] == [] and "segments" not in response


@pytest.mark.parametrize("change", [
    {"words": []}, {"words": ["hi", "extra"]}, {"words": [" "]},
    {"timestamp": [[120, 180]]}, {"sentence_info": []},
    {"sentence_info": [{"text": "hi", "start": 0, "end": 500, "timestamp": []}]},
])
def test_sensevoice_incomplete_word_timings_offer_segment_retry(monkeypatch, change):
    result = {
        "text": "hi", "words": ["hi"], "timestamp": [[100, 150]],
        "sentence_info": [{"text": "hi", "start": 100, "end": 150, "timestamp": [[100, 150]]}],
    }
    request, _ = sensevoice_request(monkeypatch, {**result, **change})
    with pytest.raises(Exception, match="segment timestamps") as exc:
        request(timestamp_granularities=["word"])
    assert exc.value.args[0] == 422
    assert request()["text"] == "hi"


@pytest.mark.parametrize(
    "preload_model, model_path, first_model",
    [
        ("auto", None, "fun-asr-nano"),
        ("sensevoice", None, "sensevoice"),
        ("paraformer", None, "paraformer"),
        ("paraformer-en", None, "paraformer-en"),
        ("fun-asr-mlt-nano", None, "fun-asr-mlt-nano"),
        ("auto", "org/local-model", "custom"),
        ("sensevoice", "org/local-model", "custom"),
    ],
)
def test_model_list_prefers_explicit_selection(monkeypatch, preload_model, model_path, first_model):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)
    app = module.create_app(device="cpu", preload_model=preload_model, model_path=model_path)

    listed = asyncio.run(app.routes[("GET", "/v1/models")]())
    assert listed["object"] == "list"
    for item in listed["data"]:
        assert item["object"] == "model"
        assert isinstance(item["created"], int) and item["created"] > 0
        assert item["owned_by"] == "funasr"
    monkeypatch.setattr(module, "time", types.SimpleNamespace(time=lambda: 1))
    assert asyncio.run(app.routes[("GET", "/v1/models")]()) == listed
    ids = [item["id"] for item in listed["data"]]
    assert ids[0] == first_model
    assert len(ids) == len(set(ids))
    presets = {
        "fun-asr-nano", "sensevoice", "paraformer", "paraformer-en",
        "fun-asr-mlt-nano", "moss-transcribe-diarize",
    }
    assert presets <= set(ids)
    assert ("custom" in ids) == bool(model_path)


def test_n8n_whisper_model_alias_uses_preloaded_model(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    response = asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="whisper-1",
            language=None,
            response_format="json",
            spk=False,
        )
    )

    assert response == {"text": "transcript"}
    assert [instance["model"] for instance in DummyAutoModel.instances] == [
        "iic/SenseVoiceSmall"
    ]


def test_paraformer_en_selects_english_model_independently_of_default(monkeypatch):
    module = load_server_app(monkeypatch)
    models = install_dummy_funasr(monkeypatch)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="paraformer")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    for name in ("paraformer-en", "paraformer-en", "paraformer"):
        response = asyncio.run(
            transcribe(file=DummyUpload(), model=name, language=None, response_format="json", spk=False)
        )
        assert response == {"text": "transcript"}
    assert [cfg["model"] for cfg in models.instances] == ["paraformer-zh", "paraformer-en"]
    assert models.instances[1]["vad_model"] == "fsmn-vad"
    assert "punc_model" not in models.instances[1]


def test_ragflow_catalog_selects_sensevoice_independently_of_default(monkeypatch):
    module = load_server_app(monkeypatch)
    models = install_dummy_funasr(monkeypatch)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="paraformer")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    for name in ("SenseVoiceSmall", "sensevoice"):
        response = asyncio.run(
            transcribe(file=DummyUpload(), model=name, language=None, response_format="json", spk=False)
        )
        assert response == {"text": "transcript"}
    assert len(models.instances) == 2
    assert models.instances[-1]["model"] == "iic/SenseVoiceSmall"


def test_text_response_format_returns_plain_text(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch, generated_text='say "hi"')
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    response = asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="sensevoice",
            language=None,
            response_format="text",
            spk=False,
        )
    )

    # OpenAI returns the bare transcript, not a JSON-encoded string.
    assert isinstance(response, PlainTextResponseStub)
    assert response.content == 'say "hi"'


def test_openai_verbose_json_preserves_speaker_labels(monkeypatch):
    module = load_server_app(monkeypatch)

    response = module.build_openai_verbose_json(
        {
            "language": "zh",
            "duration": 1.25,
            "text": "hello",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.25,
                    "text": "hello",
                    "speaker": "SPK0",
                }
            ],
        },
        requested_language=None,
    )

    assert response["segments"] == [
        {
            "id": 0,
            "start": 0.0,
            "end": 1.25,
            "text": "hello",
            "words": [],
            "speaker": "SPK0",
        }
    ]


def test_attach_speaker_labels_runs_diarization_pipeline(monkeypatch):
    import torch

    module = load_server_app(monkeypatch)
    calls = []

    class DummyClusterBackend:
        def __init__(self, merge_thr):
            assert merge_thr == 0.78

        def to(self, device):
            assert device == "cpu"
            return self

        def __call__(self, embeddings, oracle_num=None):
            assert embeddings.shape[1] == 2
            assert oracle_num is None
            calls.append("cluster")
            return module.np.zeros(embeddings.shape[0], dtype=int)

    class DummySpeakerModel:
        def generate(self, input, cache, is_final):
            assert input
            assert cache == {}
            assert is_final is True
            return [
                {"spk_embedding": torch.tensor([[1.0, 0.0]])}
                for _ in input
            ]

    def fake_sv_chunk(diarization_inputs, fs):
        assert fs == 16000
        assert diarization_inputs[0][:2] == [0.0, 2.0]
        calls.append("chunk")
        return [[0.0, 2.0, diarization_inputs[0][2]]]

    def fake_postprocess(chunks, vad_segments, labels, embeddings):
        assert vad_segments is None
        assert labels.tolist() == [0]
        assert embeddings.shape == (1, 2)
        calls.append("postprocess")
        return [[chunks[0][0], chunks[0][1], 0]]

    def fake_distribute_spk(sentences, speaker_timeline):
        assert speaker_timeline == [[0.0, 2.0, 0]]
        sentences[0]["spk"] = 0
        calls.append("distribute")

    funasr_stub = types.ModuleType("funasr")
    funasr_stub.__path__ = []
    models_stub = types.ModuleType("funasr.models")
    models_stub.__path__ = []
    campplus_stub = types.ModuleType("funasr.models.campplus")
    campplus_stub.__path__ = []
    cluster_stub = types.ModuleType("funasr.models.campplus.cluster_backend")
    cluster_stub.ClusterBackend = DummyClusterBackend
    utils_stub = types.ModuleType("funasr.models.campplus.utils")
    utils_stub.sv_chunk = fake_sv_chunk
    utils_stub.postprocess = fake_postprocess
    utils_stub.distribute_spk = fake_distribute_spk
    monkeypatch.setitem(sys.modules, "funasr", funasr_stub)
    monkeypatch.setitem(sys.modules, "funasr.models", models_stub)
    monkeypatch.setitem(sys.modules, "funasr.models.campplus", campplus_stub)
    monkeypatch.setitem(
        sys.modules, "funasr.models.campplus.cluster_backend", cluster_stub
    )
    monkeypatch.setitem(sys.modules, "funasr.models.campplus.utils", utils_stub)
    segments = [{"start": 0.0, "end": 2.0, "text": "hello"}]

    result = module.attach_speaker_labels(
        module.np.ones(32000, dtype=module.np.float32),
        16000,
        segments,
        DummySpeakerModel(),
        "cpu",
    )

    assert result == [
        {"start": 0.0, "end": 2.0, "text": "hello", "speaker": "SPK0"}
    ]
    assert calls == ["chunk", "cluster", "postprocess", "distribute"]


def test_fallback_reads_sentence_info_sentence_field(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(
        monkeypatch,
        generated_result={
            "text": "hello",
            "sentence_info": [
                {"start": 0, "end": 1250, "sentence": "hello", "spk": 1}
            ],
        },
    )
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    response = asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="sensevoice",
            language=None,
            response_format="verbose_json",
            spk=False,
        )
    )

    assert response["segments"] == [
        {
            "id": 0,
            "start": 0.0,
            "end": 1.25,
            "text": "hello",
            "words": [],
            "speaker": 1,
        }
    ]


@pytest.mark.parametrize(
    ("path", "preset"),
    [
        ("/asr", "fun-asr-nano"),
        ("/v1/audio/transcriptions", "fun-asr-nano"),
        ("/v1/audio/transcriptions", "paraformer"),
    ],
)
def test_fallback_speaker_labels_use_speech_intervals(monkeypatch, path, preset):
    module = load_server_app(monkeypatch)
    model = install_dummy_funasr(monkeypatch)
    if preset == "fun-asr-nano":
        install_dummy_vllm(monkeypatch, raise_on_load=True)

    def generate(self, **kwargs):
        result = {"text": "hello again"}
        if kwargs.get("sentence_timestamp") == "vad":
            result["sentence_info"] = [
                {"start": 50, "end": 250, "text": "hello"},
                {"start": 450, "end": 800, "text": "again"},
            ]
        return [result]

    monkeypatch.setattr(model, "generate", generate)
    diarized = []

    def attach(audio, sr, segments, speaker_model, device):
        diarized.append([(segment["start"], segment["end"]) for segment in segments])
        for index, segment in enumerate(segments):
            segment["speaker"] = f"SPK{index}"

    monkeypatch.setattr(module, "attach_speaker_labels", attach)
    wave = io.BytesIO()
    module.sf.write(wave, module.np.zeros(16000), 16000, format="WAV")
    content = wave.getvalue()

    async def read():
        return content

    app = module.create_app(device="cpu", preload_model=preset)
    transcribe = app.routes[("POST", path)]
    options = {"model": preset, "response_format": "verbose_json"} if path != "/asr" else {}
    upload = types.SimpleNamespace(filename="audio.wav", read=read)

    plain = asyncio.run(transcribe(file=upload, spk=False, **options))
    assert [(s["start"], s["end"]) for s in plain["segments"]] == [(0.0, 1.0)]
    assert "speaker" not in plain["segments"][0]
    assert not diarized

    expected = [(0.05, 0.25), (0.45, 0.8)]
    if path == "/v1/audio/transcriptions":
        timed = asyncio.run(
            transcribe(file=upload, spk=False, timestamp_granularities_array=["segment"], **options)
        )
        assert [(s["start"], s["end"]) for s in timed["segments"]] == expected
        assert all("speaker" not in s for s in timed["segments"])
        assert not diarized

    labeled = asyncio.run(transcribe(file=upload, spk=True, **options))
    assert diarized == [expected]
    assert [(s["start"], s["end"]) for s in labeled["segments"]] == expected
    assert [s["speaker"] for s in labeled["segments"]] == ["SPK0", "SPK1"]


@pytest.mark.parametrize(
    ("hub", "speaker", "speaker_hub", "preset"),
    [
        ("ms", "cam++", "ms", "fun-asr-nano"),
        ("hf", "cam++", "hf", "fun-asr-nano"),
        ("hf", "iic/speech_eres2netv2_sv_zh-cn_16k-common", "ms", "sensevoice"),
    ],
)
def test_spk_request_lazily_loads_and_reuses_speaker_model(
    monkeypatch, hub, speaker, speaker_hub, preset
):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    install_dummy_vllm(monkeypatch)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.25))
    monkeypatch.setattr(
        module.sf,
        "read",
        lambda path: (module.np.ones(20000, dtype=module.np.float32), 16000),
    )
    attach_calls = []

    def fake_attach(audio_data, sample_rate, segments, speaker_model, device):
        attach_calls.append((sample_rate, speaker_model.kwargs["model"], device))
        segments[0]["speaker"] = "SPK0"
        return segments

    monkeypatch.setattr(module, "attach_speaker_labels", fake_attach, raising=False)
    app = module.create_app(
        device="cpu",
        preload_model=preset,
        spk_model=speaker,
        hub=hub,
    )
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    assert not any(
        instance.get("model") == speaker
        for instance in DummyAutoModel.instances
    )

    for _ in range(2):
        response = asyncio.run(
            transcribe(
                file=DummyUpload(),
                model=preset,
                language=None,
                response_format="verbose_json",
                spk=True,
            )
        )
        assert response["segments"][0]["speaker"] == "SPK0"

    speaker_models = [
        instance
        for instance in DummyAutoModel.instances
        if instance.get("model") == speaker
    ]
    assert len(speaker_models) == 1
    assert speaker_models[0].get("hub", "ms") == speaker_hub
    assert attach_calls == [
        (16000, speaker, "cpu"),
        (16000, speaker, "cpu"),
    ]


def test_moss_service_uses_pinned_joint_transcription_config(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)

    module.create_app(device="cuda:0", preload_model="moss-transcribe-diarize")

    config = DummyAutoModel.instances[-1]
    assert config["model"] == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert config["model_revision"] == "e8681d68e7042738ffca8ac8212bc8fcb1131ab8"
    assert config["hub"] == "hf"
    assert config["backend"] == "hf"
    assert config["trust_remote_code"] is True
    assert "vad_model" not in config
    assert "spk_model" not in config


def test_moss_verbose_json_preserves_native_speaker_segments(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(
        monkeypatch,
        generated_result={
            "text": "hello again",
            "sentence_info": [
                {"start": 100, "end": 900, "spk": "S01", "text": "hello"},
                {"start": 950, "end": 1700, "spk": "S02", "sentence": "again"},
            ],
        },
    )
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.7))
    app = module.create_app(device="cuda:0", preload_model="moss-transcribe-diarize")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    response = asyncio.run(
        transcribe(
            file=DummyUpload(),
            model="moss-transcribe-diarize",
            language=None,
            response_format="verbose_json",
            spk=True,
        )
    )

    assert [segment["speaker"] for segment in response["segments"]] == ["S01", "S02"]
    assert [segment["text"] for segment in response["segments"]] == ["hello", "again"]
    assert not any(config.get("model") == "cam++" for config in DummyAutoModel.instances)


def test_server_versions_follow_package_version(monkeypatch):
    expected = (REPO_ROOT / "funasr" / "version.txt").read_text().strip()
    module = load_server_app(monkeypatch)
    server_module = load_server_cli()
    install_dummy_funasr(monkeypatch)

    app = module.create_app(device="cpu", preload_model="sensevoice")

    assert app.metadata["version"] == expected
    assert hasattr(server_module, "server_version_label")
    assert server_module.server_version_label() == f"FunASR Server v{expected}"


def test_server_cli_collects_repeated_cors_origins():
    module = load_server_cli()

    args = module.build_parser().parse_args(
        [
            "--cors-origin",
            "http://localhost:3000",
            "--cors-origin",
            "http://127.0.0.1:3000",
        ]
    )

    assert args.cors_origin == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def test_server_cli_accepts_speaker_model():
    module = load_server_cli()

    args = module.build_parser().parse_args(
        ["--spk-model", "iic/speech_eres2netv2_sv_zh-cn-16k-common"]
    )

    assert args.spk_model == "iic/speech_eres2netv2_sv_zh-cn-16k-common"


def test_server_cors_is_disabled_by_default(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)

    app = module.create_app(device="cpu", preload_model="sensevoice")

    assert app.middleware == []


def test_server_configures_normalized_trusted_origins(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)

    app = module.create_app(
        device="cpu",
        preload_model="sensevoice",
        cors_origins=[
            " http://localhost:3000 ",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            " ",
        ],
    )

    assert app.middleware == [
        (
            module.CORSMiddleware,
            {
                "allow_origins": [
                    "http://localhost:3000",
                    "http://127.0.0.1:3000",
                ],
                "allow_credentials": False,
                "allow_methods": ["GET", "POST", "OPTIONS"],
                "allow_headers": ["Authorization", "Content-Type"],
            },
        )
    ]


@pytest.mark.parametrize("hub", ["ms", "hf"])
def test_default_fun_asr_nano_uses_requested_hub(monkeypatch, hub):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    DummyVLLM = install_dummy_vllm(monkeypatch)

    module.create_app(device="cuda", preload_model="fun-asr-nano", hub=hub)

    assert DummyVLLM.calls[0]["model"] == "FunAudioLLM/Fun-ASR-Nano-2512"
    assert DummyVLLM.calls[0]["hub"] == hub
    assert DummyAutoModel.instances[0]["model"] == "fsmn-vad"
    assert DummyAutoModel.instances[0].get("hub", "ms") == hub


def test_default_fun_asr_nano_fallback_uses_requested_modelscope_hub(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    install_dummy_vllm(monkeypatch, raise_on_load=True)

    module.create_app(device="cuda", preload_model="fun-asr-nano", hub="ms")

    fallback = DummyAutoModel.instances[-1]
    assert fallback["model"] == "FunAudioLLM/Fun-ASR-Nano-2512"
    assert fallback["hub"] == "ms"


def test_fun_asr_nano_reuses_fallback_after_vllm_failure(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    DummyVLLM = install_dummy_vllm(monkeypatch, raise_on_load=True)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.0))

    app = module.create_app(device="cuda", preload_model="fun-asr-nano", hub="ms")

    for _ in range(2):
        assert transcribe_nano(app) == {"text": "transcript"}

    nano_fallbacks = [
        config
        for config in DummyAutoModel.instances
        if config.get("model") == "FunAudioLLM/Fun-ASR-Nano-2512"
    ]
    assert len(DummyVLLM.calls) == 1
    assert len(nano_fallbacks) == 1


@pytest.mark.parametrize(
    "texts, expected",
    [
        (["Hello world.", "How are you?"], "Hello world. How are you?"),
        (["안녕하세요.", "반갑습니다"], "안녕하세요. 반갑습니다"),
        (["Привет", "как дела"], "Привет как дела"),
        (["今天天气很好。", "我们出去玩吧"], "今天天气很好。我们出去玩吧"),
        (["今天,", "我们用 iPhone"], "今天,我们用 iPhone"),
        (["こんにちは", "元気ですか？"], "こんにちは元気ですか？"),
        (["我用 iPhone", "打电话"], "我用 iPhone打电话"),
        (["Hello.", "", "Bye."], "Hello. Bye."),
        (["Café", "élégant."], "Café élégant."),
        (["صباح", "الخير"], "صباح الخير"),
        (["ｶﾀ", "ｶﾅ"], "ｶﾀｶﾅ"),
        (["ภาษา", "ไทย"], "ภาษาไทย"),
        (["오늘。", "반갑습니다"], "오늘。 반갑습니다"),
        (["我说“好”", "2026年"], "我说“好”2026年"),
        (["我用", "iPhone 拍照"], "我用iPhone 拍照"),
        (["体温36.", "5度"], "体温36.5度"),
        (["3.", "14"], "3.14"),
        (["验证码", "12", "", "34", "56"], "验证码123456"),
        (["番号12", "34"], "番号1234"),
        (["123", "456"], "123 456"),
        (["Room 123", "456 guests"], "Room 123 456 guests"),
        (["Hello ", "world"], "Hello world"),
        (["Hello", " world"], "Hello world"),
        (["Hello", ", world"], "Hello, world"),
        (["Hello", "."], "Hello."),
        (["Hello", ".", "Bye"], "Hello. Bye"),
        (["It", "'s"], "It's"),
        (["I", "’m ready"], "I’m ready"),
        (["Room 3", ".14"], "Room 3.14"),
        (["Try", "(again)"], "Try (again)"),
    ],
)
def test_vllm_text_keeps_word_boundaries_between_vad_segments(monkeypatch, texts, expected):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    DummyVLLM = install_dummy_vllm(monkeypatch)
    vad_segments = [[index * 1000, (index + 1) * 1000] for index in range(len(texts))]
    monkeypatch.setattr(
        DummyAutoModel, "generate", lambda self, **kwargs: [{"value": vad_segments}]
    )
    monkeypatch.setattr(
        DummyVLLM, "generate", lambda self, inputs, **kwargs: [{"text": text} for text in texts]
    )
    monkeypatch.setattr(
        module.sf,
        "read",
        lambda stream: (module.np.ones(16000 * len(texts), dtype=module.np.float32), 16000),
    )
    app = module.create_app(device="cuda", preload_model="fun-asr-nano", hub="ms")

    assert transcribe_nano(app) == {"text": expected}
    result = transcribe_nano(app, "vtt")
    assert result.media_type == "text/vtt"
    assert result.content.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n")
    assert result.content.count(" --> ") == sum(bool(text.strip()) for text in texts)
    for i, text in enumerate(texts):
        cue = f"00:00:{i:02d}.000 --> 00:00:{i + 1:02d}.000"
        if text.strip():
            assert f"{cue}\n{text.strip()}\n" in result.content
        else:
            assert cue not in result.content


WEBM = b"\x1a\x45\xdf\xa3" + bytes(64)
M4A = b"\x00\x00\x00\x1cftypM4A " + bytes(64)


class ContainerUpload:
    """An upload that libsndfile rejects."""

    filename = "recording"

    def __init__(self, content):
        self.content = content

    async def read(self):
        return self.content


@pytest.mark.parametrize(
    "path, response_format",
    [
        ("/asr", None),
        ("/v1/audio/transcriptions", "verbose_json"),
        ("/v1/audio/transcriptions", "srt"),
        ("/v1/audio/transcriptions", "vtt"),
    ],
)
def test_vllm_empty_vad_returns_empty_transcription(monkeypatch, path, response_format):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    DummyVLLM = install_dummy_vllm(monkeypatch)
    decoder_calls = []
    speaker_calls = []

    def decode(self, inputs, **kwargs):
        decoder_calls.extend(len(audio) for audio in inputs)
        return [{"text": "transcript"} for _ in inputs]

    monkeypatch.setattr(DummyAutoModel, "generate", lambda self, **kwargs: [{"value": []}])
    monkeypatch.setattr(DummyVLLM, "generate", decode)
    monkeypatch.setattr(module, "attach_speaker_labels", lambda *args: speaker_calls.append(args))
    app = module.create_app(device="cuda", preload_model="fun-asr-nano")
    wav = module.io.BytesIO()
    module.sf.write(wav, module.np.zeros(16000), 16000, format="WAV")
    options = {"language": None, "spk": True}
    if path == "/asr":
        options["hotwords"] = ""
    else:
        options.update(model="fun-asr-nano", response_format=response_format)
        if response_format == "verbose_json":
            options["timestamp_granularities_array"] = ["segment", "word"]

    result = asyncio.run(
        app.routes[("POST", path)](file=ContainerUpload(wav.getvalue()), **options)
    )

    assert decoder_calls == []
    assert speaker_calls == []
    assert app.state.spk_model is None
    if response_format == "srt":
        assert result.content == ""
    elif response_format == "vtt":
        assert result.content == "WEBVTT\n\n"
    else:
        assert result["text"] == ""
        assert result["segments"] == []
        assert result["duration"] == 1.0


def install_dummy_ffmpeg(monkeypatch, module, samples=32000, bundled=False):
    """Record each FFmpeg input as (format, content, path)."""
    decoded = []

    def run(cmd, **kwargs):
        assert cmd[0] == ("optional ffmpeg" if bundled else "ffmpeg")
        path = Path(cmd[cmd.index("-i") + 1])
        decoded.append((cmd[cmd.index("-f") + 1], path.read_bytes(), path))
        return types.SimpleNamespace(stdout=bytes(2 * samples))

    provider = types.SimpleNamespace(get_ffmpeg_exe=lambda: "optional ffmpeg")
    monkeypatch.setattr("shutil.which", lambda name: None if bundled else "ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", provider)
    monkeypatch.setattr(module.subprocess, "run", run)
    return decoded


def test_missing_ffmpeg_suggests_optional_install(monkeypatch):
    module = load_server_app(monkeypatch)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)

    with pytest.raises(RuntimeError, match="pip install imageio-ffmpeg"):
        module.read_audio(WEBM)


@pytest.mark.parametrize("bundled", [False, True])
def test_ffmpeg_media_error_is_not_retried(monkeypatch, bundled):
    module = load_server_app(monkeypatch)
    calls = []
    failure = module.subprocess.CalledProcessError(1, "ffmpeg", stderr=b"invalid media")

    def run(cmd, **kwargs):
        calls.append(cmd[0])
        raise failure

    provider = types.SimpleNamespace(get_ffmpeg_exe=lambda: "optional ffmpeg")
    monkeypatch.setattr("shutil.which", lambda name: None if bundled else "ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", provider)
    monkeypatch.setattr(module.subprocess, "run", run)

    with pytest.raises(RuntimeError, match="invalid media") as error:
        module.read_audio(M4A)

    assert calls == ["optional ffmpeg" if bundled else "ffmpeg"]
    assert error.value.__cause__ is failure


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("content, input_format", [(WEBM, "matroska"), (M4A, "mov")])
@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/asr"])
def test_vllm_endpoints_decode_m4a_and_webm(monkeypatch, path, content, input_format, bundled):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)
    install_dummy_vllm(monkeypatch)
    decoded = install_dummy_ffmpeg(monkeypatch, module, bundled=bundled)
    app = module.create_app(device="cuda", preload_model="fun-asr-nano", hub="ms")
    options = {"language": None, "spk": False}
    if path == "/asr":
        options["hotwords"] = ""
    else:
        options.update(model="fun-asr-nano", response_format="verbose_json")

    result = asyncio.run(app.routes[("POST", path)](file=ContainerUpload(content), **options))

    assert result["text"] == "transcript"
    assert result["duration"] == 2.0
    assert [item[:2] for item in decoded] == [(input_format, content)]
    assert not decoded[0][2].exists()


@pytest.mark.parametrize("bundled", [False, True])
def test_fallback_times_and_diarizes_webm_with_one_decode(monkeypatch, bundled):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)
    decoded = install_dummy_ffmpeg(monkeypatch, module, bundled=bundled)
    diarized = []
    monkeypatch.setattr(
        module,
        "attach_speaker_labels",
        lambda audio, sr, segments, *args: diarized.append((len(audio), sr, segments[0]["end"])),
    )
    app = module.create_app(device="cpu", preload_model="sensevoice")

    result = asyncio.run(
        app.routes[("POST", "/v1/audio/transcriptions")](
            file=ContainerUpload(WEBM),
            model="sensevoice",
            language=None,
            response_format="verbose_json",
            spk=True,
        )
    )

    assert result["duration"] == 2.0
    assert [(s["start"], s["end"]) for s in result["segments"]] == [(0.0, 2.0)]
    assert diarized == [(32000, 16000, 2.0)]
    assert [item[0] for item in decoded] == ["matroska"]


@pytest.mark.parametrize(
    "content",
    [
        b"#EXTM3U\n#EXTINF:1,\naudio.wav\n",
        b"ffconcat version 1.0\nfile audio.wav\n",
        bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + bytes(64),  # WMA
        b"\x9d\x01\xc3\x7e" * 16,
        b"xftyp" + bytes(64),
        b"ftyp",
        b"",
    ],
    ids=["m3u8", "ffconcat", "wma", "blob", "shifted-ftyp", "short", "empty"],
)
@pytest.mark.parametrize("as_path", [False, True])
def test_read_audio_keeps_libsndfile_error_for_other_formats(
    monkeypatch, tmp_path, content, as_path
):
    module = load_server_app(monkeypatch)
    decoded = install_dummy_ffmpeg(monkeypatch, module)
    source = content
    if as_path:
        source = tmp_path / "upload.m4a"
        source.write_bytes(content)

    with pytest.raises(module.sf.LibsndfileError):
        module.read_audio(source)

    assert decoded == []


def test_read_audio_removes_temporary_file_when_write_fails(monkeypatch, tmp_path):
    module = load_server_app(monkeypatch)
    decoded = install_dummy_ffmpeg(monkeypatch, module)

    class FullDisk:
        name = str(tmp_path / "upload")

        def __enter__(self):
            Path(self.name).touch()
            return self

        def __exit__(self, *args):
            return False

        def write(self, data):
            raise OSError("No space left on device")

    monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", lambda **kwargs: FullDisk())

    with pytest.raises(OSError, match="No space left"):
        module.read_audio(WEBM)

    assert list(tmp_path.iterdir()) == []
    assert decoded == []


def test_asr_endpoint_forwards_hotwords_to_fun_asr_nano_fallback(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)
    install_dummy_vllm(monkeypatch, raise_on_load=True)
    monkeypatch.setattr(module.sf, "info", lambda path: types.SimpleNamespace(duration=1.0))
    app = module.create_app(device="cuda", preload_model="fun-asr-nano", hub="ms")
    asr = app.routes[("POST", "/asr")]

    asr_result = asyncio.run(
        asr(file=DummyUpload(), language=None, hotwords="FunASR, 达摩院,", spk=False)
    )

    assert asr_result["text"] == "transcript"
    assert DummyAutoModel.generate_calls[-1]["hotwords"] == ["FunASR", "达摩院"]


def test_partial_vllm_setup_is_not_cached_after_fallback_failure(monkeypatch):
    module = load_server_app(monkeypatch)
    nano_model = "FunAudioLLM/Fun-ASR-Nano-2512"
    DummyAutoModel = install_dummy_funasr(
        monkeypatch,
        fail_once_for_models=("fsmn-vad", nano_model),
    )
    DummyVLLM = install_dummy_vllm(monkeypatch)
    monkeypatch.setattr(
        module.sf,
        "read",
        lambda stream: (module.np.ones(16000, dtype=module.np.float32), 16000),
    )

    app = module.create_app(device="cuda", preload_model="sensevoice", hub="ms")

    with pytest.raises(RuntimeError, match=f"{nano_model} unavailable"):
        transcribe_nano(app)

    assert app.state.engine is None

    assert transcribe_nano(app) == {"text": "transcript"}
    assert len(DummyVLLM.calls) == 2
    assert len([attempt for attempt in DummyAutoModel.attempts if attempt.get("model") == "fsmn-vad"]) == 2


def test_custom_transcription_requires_model_path(monkeypatch):
    module = load_server_app(monkeypatch)
    install_dummy_funasr(monkeypatch)
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]

    listed = asyncio.run(app.routes[("GET", "/v1/models")]())
    available = [item["id"] for item in listed["data"]]
    assert "custom" not in available
    with pytest.raises(module.HTTPException) as exc:
        asyncio.run(
            transcribe(
                file=DummyUpload(), model="custom", language="ko", response_format="json", spk=False
            )
        )

    assert exc.value.args[0] == 400
    assert exc.value.args[1].endswith(", ".join(available))


def test_custom_model_path_fallback_uses_empty_config_and_requested_hub(monkeypatch):
    module = load_server_app(monkeypatch)
    DummyAutoModel = install_dummy_funasr(monkeypatch)

    app = module.create_app(
        device="cpu",
        preload_model="sensevoice",
        model_path="org/custom-sensevoice",
        hub="hf",
    )

    assert DummyAutoModel.instances[0]["model"] == "org/custom-sensevoice"
    assert DummyAutoModel.instances[0]["hub"] == "hf"
    assert app.state.fallback_models["custom"] is not None


def test_mlt_preload_routes_both_endpoints_without_loading_nano(monkeypatch):
    module = load_server_app(monkeypatch)
    monkeypatch.setattr(module, "Form", lambda default=None, **kwargs: default)
    monkeypatch.setattr(module.sf, "info", lambda _: types.SimpleNamespace(duration=2.0))
    import funasr._mlt  # Load before replacing the package with the model stub.

    models = install_dummy_funasr(monkeypatch, generated_result={
        "text": "نعم، شكراً.", "sentence_info": [
            {"start": 120, "end": 1540, "text": "نعم، شكراً."}
        ],
    })
    app = module.create_app(device="cpu", preload_model="fun-asr-mlt-nano", hub="hf")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]
    for options in (
        {}, {"model": "whisper-1"}, {"model": "fun-asr-mlt-nano"}, {"model": "Fun-ASR-MLT-Nano"}
    ):
        result = asyncio.run(transcribe(file=DummyUpload(), language="ar",
                                        response_format="verbose_json", **options))
        assert result["language"] == "ar"
        assert result["segments"][0]["start"] == 0.12
        assert result["text"] == "نعم، شكراً."
        assert models.generate_calls[-1]["language"] == "阿拉伯语"
    asr = app.routes[("POST", "/asr")]
    asyncio.run(asr(file=DummyUpload(), language="auto", hotwords="App, Test"))
    assert models.generate_calls[-1].get("language") is None
    assert models.generate_calls[-1]["hotwords"] == ["App", "Test"]
    assert all(call["sentence_timestamp"] == "vad" for call in models.generate_calls)
    assert len(models.instances) == 1
    config = models.instances[0]
    assert config["model"] == "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
    assert config["vad_model"] == "fsmn-vad" and "punc_model" not in config
    assert config["hub"] == "hf"


def test_mlt_lazy_route_rejects_unknown_language_before_load(monkeypatch):
    module = load_server_app(monkeypatch)
    import funasr._mlt

    models = install_dummy_funasr(monkeypatch)
    app = module.create_app(device="cpu", preload_model="sensevoice")
    transcribe = app.routes[("POST", "/v1/audio/transcriptions")]
    with pytest.raises(module.HTTPException, match="Unsupported language") as error:
        asyncio.run(transcribe(file=DummyUpload(), model="fun-asr-mlt-nano", language="ru"))
    assert error.value.args[0] == 400
    assert len(models.instances) == 1
    assert not models.generate_calls
