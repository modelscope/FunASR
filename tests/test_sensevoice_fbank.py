"""SenseVoiceSmall inference with waveforms and precomputed filterbanks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from funasr.models.sense_voice.model import SenseVoiceSmall


def _decode(
    features, lengths=None, *, timestamps=False, ctc=None, ban_emo_unk=False, frontend=None, output_dir=None
):
    # Four query positions, then one CTC label per frame. Extra frames spell "bad".
    def encoder(speech, counts):
        logits = torch.full((*speech.shape[:2], 9), -12.0)
        labels = torch.tensor([0, 0, 0, 0, 1, 2, 3, 4, 5])[: speech.size(1)]
        logits[:, torch.arange(speech.size(1)), labels] = 12.0
        assert counts.shape == (speech.size(0),)
        return logits, counts

    vocab = "_okbad"
    tokenizer = SimpleNamespace(
        decode=lambda ids: "".join(vocab[i] for i in ids),
        text2tokens=lambda text: ["tag"] * 4 + list(text),
        tokens2ids=lambda tokens: [[vocab.index(t)] for t in tokens],
    )
    model = SimpleNamespace(
        blank_id=0,
        ignore_id=-1,
        emo_dict={"unk": 7},
        lid_dict={"auto": 0},
        textnorm_dict={"woitn": 0},
        embed=torch.nn.Embedding(3, 8),
        encoder=encoder,
        ctc=ctc or SimpleNamespace(log_softmax=lambda x: x.log_softmax(-1)),
        post=lambda spans, **kwargs: SenseVoiceSmall.post(None, spans, **kwargs),
    )
    results, _ = SenseVoiceSmall.inference(
        model,
        features,
        data_lengths=lengths,
        key=["a", "b"],
        tokenizer=tokenizer,
        device="cpu",
        data_type="fbank" if frontend is None else "sound",
        frontend=frontend,
        output_dir=output_dir,
        output_timestamp=timestamps,
        ban_emo_unk=ban_emo_unk,
    )
    return results


def test_timestamp_batch_reuses_unmodified_ctc_scores():
    logits = torch.full((2, 9, 9), -12.0)
    logits[:, torch.arange(9), [0, 0, 0, 0, 1, 0, 2, 3, 4]] = 12.0
    logits[:, 4, 7] = 15.0  # Suppress the unknown emotion only during decoding.
    scores = logits.log_softmax(-1)
    original = scores.clone()
    ctc = SimpleNamespace(log_softmax=Mock(return_value=scores))
    results = _decode(
        torch.zeros(2, 5, 8), torch.tensor([3, 5]), timestamps=True, ctc=ctc, ban_emo_unk=True
    )

    assert [item["text"] for item in results] == ["ok", "okba"]
    assert all(item["timestamp"] for item in results)
    ctc.log_softmax.assert_called_once()
    assert torch.equal(scores, original)


def test_reusing_lengths_keeps_padding_out_of_text_and_timestamps():
    features = torch.randn(2, 5, 8)
    lengths = torch.tensor([2, 5], dtype=torch.int32)
    first = _decode(features, lengths)
    second = _decode(features, lengths, timestamps=True)
    assert [r["text"] for r in first] == ["ok", "okbad"]
    assert [r["text"] for r in second] == ["ok", "okbad"]
    assert second[0]["timestamp"] == [[0, 90]]
    assert lengths.tolist() == [2, 5]


@pytest.mark.parametrize("shape, rows", [((2, 8), 1), ((1, 2, 8), 1), ((2, 2, 8), 2)])
def test_missing_lengths_use_all_frames_for_every_row(shape, rows):
    results = _decode(torch.zeros(shape))
    assert [r["text"] for r in results] == ["ok"] * rows


@pytest.mark.parametrize("count", [2, torch.tensor(2), [2], torch.tensor([[2]])])
def test_single_item_length(count):
    assert _decode(torch.zeros(5, 8), count) == [{"key": "a", "text": "ok"}]


def test_column_lengths_and_empty_row():
    lengths = torch.tensor([[0], [2]])
    assert _decode(torch.zeros(2, 5, 8), lengths) == [
        {"key": "a", "text": ""},
        {"key": "b", "text": "ok"},
    ]
    assert lengths.tolist() == [[0], [2]]


@pytest.mark.parametrize(
    "lengths",
    [
        [-1, 2], [6, 2], [1], [1, 2, 3], [[1, 2]], [1.5, 2],
        [True, False], [float("nan"), 2], [float("inf"), 2],
    ],
)
def test_invalid_lengths_are_rejected(lengths):
    with pytest.raises(ValueError, match="data_lengths"):
        _decode(torch.zeros(2, 5, 8), torch.tensor(lengths))


@pytest.mark.parametrize("shape", [(5,), (1, 2, 5, 8)])
def test_invalid_feature_rank(shape):
    with pytest.raises(ValueError, match="fbank"):
        _decode(torch.zeros(shape))


class _Frontend:
    fs = 16000
    frame_shift = 10
    lfr_n = 6

    def __call__(self, samples, lengths):
        # Identical features for all inputs. Only the original PCM tells them apart.
        batch = samples.shape[0]
        return torch.ones(batch, 2, 8), torch.full((batch,), 2)


@pytest.mark.parametrize("silent_idx", [0, 1])
def test_digital_silence_preserves_batch_keys_and_weak_audio(tmp_path, silent_idx):
    batch = [torch.zeros(1600), torch.zeros(1600)]
    batch[1 - silent_idx][-1] = 1 / 32768
    results = _decode(
        batch, frontend=_Frontend(), timestamps=True, output_dir=tmp_path
    )
    assert [row["key"] for row in results] == ["a", "b"]
    assert results[silent_idx] == {"key": ["a", "b"][silent_idx], "text": ""}
    assert results[1 - silent_idx]["text"] == "ok"
    assert results[1 - silent_idx]["timestamp"] == [[0, 90]]
    assert results[1 - silent_idx]["words"] == ["ok"]
    assert (tmp_path / "1best_recog" / "text").read_text() == "".join(
        f"{row['key']} {row['text']}\n" for row in results
    )


def test_single_zero_waveform():
    assert _decode(torch.zeros(1600), frontend=_Frontend()) == [{"key": "a", "text": ""}]
