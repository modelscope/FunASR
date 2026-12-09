"""Model vocabulary IDs must reach callers as pieces, not BPE-decoded text."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import sentencepiece as spm
import torch

from funasr.models.e_paraformer.model import EParaformer
from funasr.models.paraformer.model import Paraformer
from funasr.tokenizer.build_tokenizer import build_tokenizer
from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer
from funasr.utils.timestamp_tools import cif_wo_hidden, ts_prediction_lfr6_standard


@pytest.fixture(scope="module")
def bpe_model(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("sentencepiece") / "tiny"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(
            ["hello world", "hello there", "he tried to think how it could be", "你好 world"] * 20
        ),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=48,
        user_defined_symbols=["<|en|>"],
        shuffle_input_sentence=False,
        num_threads=1,
        minloglevel=2,
    )
    return str(prefix.with_suffix(".model"))


def vocabulary(bpe_model, reordered=True):
    sp = spm.SentencePieceProcessor(model_file=bpe_model)
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    return list(reversed(pieces)) if reordered else pieces


@pytest.mark.parametrize("storage", ["list", "tuple", "json", "txt"])
def test_reordered_vocabulary_decodes_expected_text(bpe_model, tmp_path, storage):
    tokens = vocabulary(bpe_model)
    token_list = tokens
    if storage == "tuple":
        token_list = tuple(tokens)
    elif storage in ("json", "txt"):
        path = tmp_path / ("tokens." + storage)
        content = json.dumps(tokens) if storage == "json" else "\n".join(tokens) + "\n"
        path.write_text(content, encoding="utf-8")
        token_list = str(path)
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=token_list)
    pieces = tokenizer.text2tokens("hello world")
    model_ids = [tokens.index(piece) for piece in pieces]

    # Establish that the two vocabularies really assign different meanings to IDs.
    assert tokenizer.decode(model_ids) != "hello world"
    result = tokenizer.ids2tokens(model_ids)

    assert result == pieces
    assert tokenizer.tokens2text(result) == "hello world"


@pytest.mark.parametrize("text", ["hello world", "你好 world", "<|en|> hello world", ""])
def test_matching_vocabulary_preserves_text_and_piece_boundaries(bpe_model, text):
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=vocabulary(bpe_model, False))
    ids = tokenizer.encode(text)

    pieces = tokenizer.ids2tokens(ids)

    assert pieces == tokenizer.text2tokens(text)
    assert tokenizer.tokens2text(pieces) == tokenizer.decode(ids) == text


@pytest.mark.parametrize("container", [list, tuple, iter, np.asarray])
def test_model_ids_accept_base_tokenizer_containers(bpe_model, container):
    tokens = vocabulary(bpe_model)
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=tokens)
    ids = [tokens.index(piece) for piece in tokenizer.text2tokens("hello world")]

    assert tokenizer.tokens2text(tokenizer.ids2tokens(container(ids))) == "hello world"


def test_special_tokens_and_model_only_ids_are_preserved(bpe_model):
    tokens = vocabulary(bpe_model) + ["<blank>"]
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=tokens)
    pieces = ["<s>", "<unk>", "<|en|>", "▁", "▁", "</s>", "<blank>"]

    assert tokenizer.ids2tokens([tokens.index(piece) for piece in pieces]) == pieces
    assert tokenizer.ids2tokens([]) == []


def test_model_ids_require_one_dimensional_numpy_array(bpe_model):
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=vocabulary(bpe_model))

    with pytest.raises(ValueError, match="Must be 1 dim ndarray"):
        tokenizer.ids2tokens(np.array([[1, 2]]))


@pytest.mark.parametrize("construction", ["omitted", "none", "build_tokenizer"])
def test_without_vocabulary_preserves_legacy_text_decode(bpe_model, construction):
    if construction == "build_tokenizer":
        tokenizer = build_tokenizer("bpe", bpemodel=bpe_model)
    elif construction == "none":
        tokenizer = SentencepiecesTokenizer(bpe_model, token_list=None)
    else:
        tokenizer = SentencepiecesTokenizer(bpe_model)
    ids = tokenizer.encode("hello world")

    assert tokenizer.ids2tokens(ids) == "hello world"
    assert tokenizer.ids2tokens(line=ids) == "hello world"
    assert tokenizer.ids2tokens([ids, ids]) == ["hello world", "hello world"]
    assert tokenizer.ids2tokens([]) == ""


def test_encode_decode_and_legacy_keyword_remain_sentencepiece_operations(bpe_model):
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=vocabulary(bpe_model))
    ids = tokenizer.encode("hello world")
    model_ids = [tokenizer.token_list.index(p) for p in tokenizer.text2tokens("hello world")]

    assert tokenizer.tokens2ids("hello world") == ids
    assert tokenizer.decode(ids) == "hello world"
    assert tokenizer.tokens2text(tokenizer.ids2tokens(line=model_ids, unused=True)) == "hello world"


def test_paraformer_inference_uses_model_pieces_and_filters_control_ids(bpe_model, tmp_path):
    tokens = ["<blank>", "<s>", "</s>"] + [
        p for p in vocabulary(bpe_model) if p not in ("<s>", "</s>")
    ]
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=tokens)
    pieces = tokenizer.text2tokens("hello world")
    ids = [0, 1] + [tokens.index(p) for p in pieces] + [2, 0]
    scores = torch.full((1, len(ids), len(tokens)), -10.0)
    scores[0, torch.arange(len(ids)), ids] = 10.0
    lengths = torch.tensor([len(ids)])
    speech = torch.zeros(1, len(ids), 2)
    # Only the acoustic stages are controlled; the actual inference method,
    # tokenizer, special-ID filtering, text conversion and writer all run.
    state = SimpleNamespace(
        beam_search=None,
        sos=1,
        eos=2,
        blank_id=0,
        encode=lambda *args: (speech, lengths),
        calc_predictor=lambda *args: (speech, lengths.float(), None, None),
        cal_decoder_with_predictor=lambda *args: (scores, lengths),
    )

    results, _ = Paraformer.inference(
        state,
        speech,
        data_lengths=lengths,
        key=["sample"],
        tokenizer=tokenizer,
        data_type="fbank",
        device="cpu",
        output_dir=str(tmp_path),
    )

    assert results == [{"key": "sample", "text": "hello world"}]
    assert (tmp_path / "1best_recog" / "token").read_text().strip() == (
        "sample " + " ".join(pieces)
    )


@pytest.mark.parametrize("with_unk", [False, True])
def test_paraformer_word_timestamps_line_up_with_decoded_text(bpe_model, with_unk):
    tokens = ["<blank>", "<s>", "</s>"] + [
        p for p in vocabulary(bpe_model) if p not in ("<s>", "</s>")
    ]
    tokenizer = SentencepiecesTokenizer(bpe_model, token_list=tokens)
    pieces = tokenizer.text2tokens("he tried to think")
    if with_unk:
        pieces = pieces[:1] + ["<unk>"] + pieces[1:]
    ids = [tokens.index(p) for p in pieces]
    scores = torch.full((1, len(ids), len(tokens)), -10.0)
    scores[0, torch.arange(len(ids)), ids] = 10.0
    frames = 4 * (len(ids) + 1)
    speech = torch.zeros(1, frames, 2)
    lengths = torch.tensor([frames])
    # flat alphas with no peaks: the real timestamp helper renormalizes them and
    # places one fire per piece
    state = SimpleNamespace(
        beam_search=None,
        sos=1,
        eos=2,
        blank_id=0,
        encode=lambda *args: (speech, lengths),
        calc_predictor=lambda *args: (
            speech,
            torch.tensor([float(len(ids))]),
            torch.ones(1, frames),
            torch.zeros(1, frames),
        ),
        cal_decoder_with_predictor=lambda *args: (scores, torch.tensor([len(ids)])),
    )

    results, _ = Paraformer.inference(
        state,
        speech,
        data_lengths=lengths,
        key=["sample"],
        tokenizer=tokenizer,
        data_type="fbank",
        device="cpu",
        output_timestamp=True,
    )

    words = results[0]["text"].split()
    assert words[0] == "he"
    assert words[-1] == "think"
    assert len(results[0]["timestamp"]) == len(words) == (5 if with_unk else 4)


@pytest.mark.parametrize("model", [Paraformer, EParaformer])
@pytest.mark.parametrize("vocab", ["native", "listed", "reordered"])
def test_acoustic_piece_boundaries(bpe_model, model, vocab):
    pieces_by_id = vocabulary(bpe_model, reordered=False)
    if vocab == "reordered":
        pieces_by_id[3:] = reversed(pieces_by_id[3:])
    tokenizer = SentencepiecesTokenizer(
        bpe_model, token_list=None if vocab == "native" else pieces_by_id
    )
    words = ["hello", "there"]
    groups = [tokenizer.text2tokens(w) for w in words]
    pieces = sum(groups, [])
    ids = [pieces_by_id.index(p) for p in pieces]
    assert min(ids) > 2 and pieces == tokenizer.text2tokens(" ".join(words))
    assert all(group[0].startswith("\u2581") and group[0] != "\u2581" for group in groups)
    assert len(pieces) < len(" ".join(words))

    # Distinct, exactly representable masses: one real CIF fire per group of frames.
    widths = [[4, 8, 2][i % 3] for i in range(len(ids) + 1)]
    alphas = torch.cat([torch.full((w,), 1.0 / w) for w in widths])[None, :]
    peaks = cif_wo_hidden(alphas.clone(), threshold=1.0 - 1e-4)
    assert (peaks >= 1.0 - 1e-4).sum() == len(ids) + 1
    _, spans = ts_prediction_lfr6_standard(alphas.clone(), peaks.clone(), pieces, upsample_rate=1)
    n = len(groups[0])
    expected = [[spans[0][0], spans[n - 1][1]], [spans[n][0], spans[-1][1]]]
    speech = torch.zeros(1, alphas.shape[1], 2)
    lengths = torch.tensor([alphas.shape[1]])
    scores = torch.full((1, len(ids), len(pieces_by_id)), -10.0)
    scores[0, torch.arange(len(ids)), ids] = 10.0
    state = SimpleNamespace(
        beam_search=None, blank_id=0, sos=1, eos=2,
        encode=lambda *args: (speech, lengths),
        calc_predictor=lambda *args: (speech, torch.tensor([float(len(ids))]), alphas, peaks),
        cal_decoder_with_predictor=lambda *args: (scores, torch.tensor([len(ids)])),
    )
    rows, _ = model.inference(
        state, speech, data_lengths=lengths[:, None], key=["utt"], tokenizer=tokenizer,
        data_type="fbank", device="cpu", pred_timestamp=True,
    )
    assert rows == [{"key": "utt", "text": " ".join(words), "timestamp": expected}]
