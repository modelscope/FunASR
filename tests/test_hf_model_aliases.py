from funasr.cli import MODEL_CONFIGS
from funasr.download import download_model_from_hub
from funasr.download.name_maps_from_hub import name_maps_hf


def test_hf_paraformer_en_alias_targets_english_checkpoint():
    assert name_maps_hf["paraformer-en"] == "funasr/paraformer-en"


def test_hf_cli_sensevoice_default_downloads_huggingface_repo(monkeypatch, tmp_path):
    requested = []

    def fake_download(model, *args, **kwargs):
        requested.append(model)
        return str(tmp_path)

    monkeypatch.setattr(download_model_from_hub, "get_or_download_model_dir_hf", fake_download)

    download_model_from_hub.download_model(model=MODEL_CONFIGS["sensevoice"]["model"], hub="hf")

    assert requested == ["FunAudioLLM/SenseVoiceSmall"]
