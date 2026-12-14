"""SenseVoice word timestamps follow the original SentencePiece boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import sentencepiece as spm
import torch

from funasr.models.sense_voice.model import SenseVoiceSmall
from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer


@pytest.mark.parametrize(
    ("tokens", "words", "timestamps"),
    [
        pytest.param(
            ["\u2581Hello", "\u2581world", "."],
            ["Hello", "world", "."],
            [[0, 125], [125, 250], [250, 375]],
            id="first-word-marker",
        ),
        pytest.param(
            ["\u2581Hel", "lo", "\u2581world", "."],
            ["Hello", "world", "."],
            [[0, 250], [250, 375], [375, 500]],
            id="first-word-subpieces",
        ),
        pytest.param(
            ["Hel", "lo", "\u2581wor", "ld", "."],
            ["Hello", "world", "."],
            [[0, 250], [250, 500], [500, 625]],
            id="unmarked-first-word-and-later-boundary",
        ),
        pytest.param(
            ["\u2581", "\u2581Hel", "lo"],
            ["Hello"],
            [[125, 375]],
            id="standalone-leading-marker",
        ),
        pytest.param(
            ["\u2581", "Hel", "lo"],
            ["Hello"],
            [[125, 375]],
            id="standalone-marker-before-unmarked-word",
        ),
        pytest.param(
            ["\u2581\u4f60", "\u597d", "\u3002"],
            ["\u4f60", "\u597d", "\u3002"],
            [[0, 125], [125, 250], [250, 375]],
            id="chinese-first-word",
        ),
        pytest.param(
            ["\u2581Hello", "\u4e16", "\u754c"],
            ["Hello", "\u4e16", "\u754c"],
            [[0, 125], [125, 250], [250, 375]],
            id="mixed-script-boundaries",
        ),
        pytest.param(["\u2581", "\u2581"], [], [], id="only-markers"),
        pytest.param([], [], [], id="empty"),
        pytest.param(
            ["under\u2581score"], ["under\u2581score"], [[0, 125]], id="nonleading-marker"
        ),
        pytest.param(
            ["\u2581I'm", "\u2581here", "."],
            ["I'm", "here", "."],
            [[0, 125], [125, 250], [250, 375]],
            id="preserve-punctuation",
        ),
        pytest.param(
            ["A", "\u2581B", "C"], ["A", "BC"], [[0, 125], [125, 375]], id="word-boundary"
        ),
        pytest.param(
            ["Hello", "\u2581", "world"],
            ["Hello", "world"],
            [[0, 125], [250, 375]],
            id="standalone-word-boundary",
        ),
        pytest.param(
            ["\u2581Hel", "lo", "\u2581", "wor", "ld"],
            ["Hello", "world"],
            [[0, 250], [375, 625]],
            id="subpieces-around-standalone-boundary",
        ),
        pytest.param(
            ["Hello", "\u2581", "\u2581", "world"],
            ["Hello", "world"],
            [[0, 125], [375, 500]],
            id="repeated-standalone-boundaries",
        ),
    ],
)
def test_post_preserves_word_boundaries_and_timestamp_alignment(tokens, words, timestamps):
    token_timestamps = [[token, index / 8, (index + 1) / 8] for index, token in enumerate(tokens)]
    original = deepcopy(token_timestamps)

    # post uses no model state; importing the real class requires no checkpoint.
    result_timestamps, result_words = SenseVoiceSmall.post(None, token_timestamps)

    assert result_words == words
    assert result_timestamps == timestamps
    assert len(result_words) == len(result_timestamps)
    assert token_timestamps == original


def _infer(tokenizer, frames, blank_id=0):
    # Supply deterministic emissions, keeping the real CTC alignment and postprocessing.
    logits = torch.full((1, len(frames), 125), -12.0)
    logits[0, torch.arange(len(frames)), frames] = 12.0
    model = SimpleNamespace(
        blank_id=blank_id,
        ignore_id=-1,
        lid_dict={"auto": 0},
        textnorm_dict={"woitn": 0},
        embed=torch.nn.Embedding(3, 8),
        encoder=lambda speech, lengths: (logits, lengths),
        ctc=SimpleNamespace(log_softmax=lambda x: x.log_softmax(-1)),
        post=lambda spans: SenseVoiceSmall.post(None, spans),
    )
    features = torch.zeros(1, len(frames) - 4, 8)
    results, _ = SenseVoiceSmall.inference(
        model,
        features,
        data_lengths=torch.tensor([features.size(1)]),
        key=["sample"],
        tokenizer=tokenizer,
        data_type="fbank",
        device="cpu",
        output_timestamp=True,
    )
    return results[0]


def test_reencoded_bpe_piece_keeps_its_full_span_and_following_punctuation(tmp_path):
    tags = ["<|en|>", "<|NEUTRAL|>", "<|Speech|>", "<|woitn|>"]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["a b"] * 4 + ["a bc."]),
        model_prefix=str(tmp_path / "tiny"),
        model_type="bpe",
        user_defined_symbols=tags,
        add_dummy_prefix=False,
        vocab_size=14,
        num_threads=1,
        shuffle_input_sentence=False,
        minloglevel=2,
    )
    tokenizer = SentencepiecesTokenizer(tmp_path / "tiny.model")
    text = "".join(tags) + "a bc."
    pieces = tokenizer.text2tokens(text)[4:]
    assert pieces == ["a", "▁bc", "."]
    assert [len(ids) for ids in tokenizer.tokens2ids(pieces)] == [1, 2, 1]
    frames = tokenizer.encode(text)

    # A blank before the period leaves exactly four frames for the four targets.
    result = _infer(tokenizer, frames[:-1] + [0, frames[-1]])
    assert result["text"] == text
    assert result["words"] == ["a", "bc", "."]
    assert result["timestamp"] == [[0, 30], [30, 150], [150, 210]]

    # Three frames cannot cover these targets. Keep the transcript without false timings.
    assert _infer(tokenizer, frames) == {"key": "sample", "text": text}


@pytest.mark.parametrize("blank", [0, 1])
def test_repeated_ids_separated_by_blanks_keep_their_piece_boundaries(blank):
    tokenizer = SimpleNamespace(
        decode=lambda ids: "你好",
        text2tokens=lambda text: ["tag"] * 4 + ["你", "好"],
        tokens2ids=lambda tokens: [[7, 7], [7, 8]],
    )
    frames = [blank] * 4 + [7, 7, blank, 7, blank, 7, 8, 8, blank]
    result = _infer(tokenizer, frames, blank)
    assert result["words"] == ["你", "好"]
    assert result["timestamp"] == [[0, 210], [270, 450]]


def test_empty_marker_ids_keep_the_fallback_and_word_boundary():
    tokenizer = SimpleNamespace(
        decode=lambda ids: "ab cd",
        text2tokens=lambda text: ["tag"] * 4 + ["ab", "▁", "cd"],
        tokens2ids=lambda tokens: [[7], [], [8]],
    )
    result = _infer(tokenizer, [0] * 4 + [7, 124, 8])
    assert result["words"] == ["ab", "cd"]
    assert result["timestamp"] == [[0, 30], [90, 150]]
