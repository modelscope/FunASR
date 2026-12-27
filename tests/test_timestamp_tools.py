import importlib.util
from pathlib import Path

import pytest
import torch

from funasr.utils.postprocess_utils import sentence_postprocess
from funasr.utils.timestamp_tools import (
    cif_wo_hidden,
    timestamp_sentence,
    timestamp_sentence_en,
    ts_prediction_lfr6_standard,
)


@pytest.mark.parametrize("return_raw_text", [False, True])
@pytest.mark.parametrize("words", [" ", "你"])
def test_timestamp_sentence_handles_empty_segment(words, return_raw_text):
    timestamps = [[0, 100], [100, 220]]
    result = timestamp_sentence([3, 3], timestamps, words, return_raw_text=return_raw_text)

    expected = [
        {"text": words.strip() + "。", "start": 0, "end": 100, "timestamp": [[0, 100]]},
        {"text": "。", "start": 100, "end": 220, "timestamp": [[100, 220]]},
    ]
    if return_raw_text:
        expected[0]["raw_text"] = words.strip()
        expected[1]["raw_text"] = ""
    assert result == expected


@pytest.mark.parametrize("return_raw_text", [False, True])
def test_timestamp_sentence_preserves_chinese_timing(return_raw_text):
    result = timestamp_sentence(
        [1, 3], [[0, 100], [100, 220]], "你 好", return_raw_text=return_raw_text
    )
    expected = {"text": "你好。", "start": 0, "end": 220, "timestamp": [[0, 100], [100, 220]]}
    if return_raw_text:
        expected["raw_text"] = "你 好"
    assert result == [expected]


def test_timestamp_sentence_en_handles_whitespace_only_segment():
    result = timestamp_sentence_en(
        punc_id_list=[3],
        timestamp_postprocessed=[[0, 100]],
        text_postprocessed=" ",
        return_raw_text=True,
    )

    assert result == [
        {
            "text": ".",
            "start": 0,
            "end": 100,
            "timestamp": [[0, 100]],
            "raw_text": "",
        }
    ]


def test_timestamp_sentence_en_preserves_normal_sentence_output():
    result = timestamp_sentence_en(
        punc_id_list=[1, 3],
        timestamp_postprocessed=[[0, 100], [100, 220]],
        text_postprocessed="hello world",
        return_raw_text=True,
    )

    assert result == [
        {
            "text": "hello world.",
            "start": 0,
            "end": 220,
            "timestamp": [[0, 100], [100, 220]],
            "raw_text": "hello world",
        }
    ]


def test_timestamp_sentence_en_missing_trailing_timestamp_matches_zh_fallback():
    # timestamp_postprocessed is one entry shorter than punc_id_list/text_postprocessed,
    # the mismatch the function itself warns about. The second sentence ("bar.") has no
    # timestamp for its only word, so both boundaries must be unknown.
    punc_id_list = [1, 3, 3]
    timestamp_postprocessed = [[0, 100], [100, 200]]
    text_postprocessed = "hello world bar"

    en_result = timestamp_sentence_en(punc_id_list, timestamp_postprocessed, text_postprocessed)
    zh_result = timestamp_sentence(punc_id_list, timestamp_postprocessed, text_postprocessed)

    for result in (en_result, zh_result):
        assert result[0]["end"] == 200
        assert result[1]["start"] is None
        assert result[1]["end"] is None


def test_timestamp_sentence_does_not_prefix_latin_text_with_a_space():
    mixed = timestamp_sentence(
        punc_id_list=[1, 2, 1, 1, 3],
        timestamp_postprocessed=[[0, 100], [100, 200], [200, 300], [300, 400], [400, 500]],
        text_postprocessed="我 用 iphone pro max",
        return_raw_text=True,
    )
    assert [sentence["text"] for sentence in mixed] == ["我用，", "iphone pro max。"]
    assert [sentence["raw_text"] for sentence in mixed] == ["我 用", "iphone pro max"]

    english = timestamp_sentence(
        [1, 3, 1],
        [[0, 100], [100, 200], [200, 300]],
        "hello world again",
    )
    assert [sentence["text"] for sentence in english] == ["hello world。", "again"]

    chinese = timestamp_sentence(
        [1, 3],
        [[0, 100], [100, 200]],
        "你好 世界",
    )
    assert chinese[0]["text"] == "你好世界。"


def test_timestamp_sentence_raw_text_keeps_token_separators():
    result = timestamp_sentence(
        punc_id_list=[1, 2, 1, 1, 3],
        timestamp_postprocessed=[[0, 100], [100, 200], [200, 300], [300, 400], [400, 500]],
        text_postprocessed="我 用 iphone pro max",
        return_raw_text=True,
    )

    assert [sentence["raw_text"] for sentence in result] == ["我 用", "iphone pro max"]


@pytest.mark.parametrize(
    ("splitter", "words", "first", "last"),
    [
        (timestamp_sentence, "你 好 世界", "你好。", "世界"),
        (timestamp_sentence_en, "hello world again", "hello world.", "again"),
    ],
)
def test_timestamp_sentence_keeps_unpunctuated_tail(splitter, words, first, last):
    result = splitter(
        [1, 3, 1],
        [[0, 100], [100, 200], [200, 300]],
        words,
        return_raw_text=True,
    )

    assert [sentence["text"].strip() for sentence in result] == [first, last]
    assert result[-1] == {
        "text": last,
        "start": 200,
        "end": 300,
        "timestamp": [[200, 300]],
        "raw_text": last,
    }


@pytest.mark.parametrize("splitter", [timestamp_sentence, timestamp_sentence_en])
def test_timestamp_sentence_does_not_emit_tail_without_its_timestamp(splitter):
    result = splitter(
        [1, 3, 1],
        [[0, 100], [100, 200]],
        "hello world again",
    )

    assert len(result) == 1
    assert result[0]["end"] == 200


@pytest.mark.parametrize("punc_id_list", [None, []])
def test_timestamp_sentence_without_punctuation_returns_string_text(punc_id_list):
    timestamps = [[0, 100], [100, 200]]

    zh = timestamp_sentence(punc_id_list, timestamps, "你 好", return_raw_text=True)
    en = timestamp_sentence_en(punc_id_list, timestamps, "hello world", return_raw_text=True)

    assert zh == [
        {"text": "你好", "start": 0, "end": 200, "timestamp": timestamps, "raw_text": "你 好"}
    ]
    assert en == [
        {"text": "hello world", "start": 0, "end": 200, "timestamp": timestamps, "raw_text": "hello world"}
    ]


@pytest.mark.parametrize(
    "alphas, tokens, expected",
    [
        # Captured from a ~120 ms SEACO Paraformer segment (#3934).
        ([0.0335148, 0.0, 0.0, 0.0, 0.2435439, 1.7229414], ["嗯"], [[70, 120]]),
        ([0.0, 0.0, 1.0, 0.0, 0.0, 2.0], ["你", "好"], [[10, 70], [70, 120]]),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 3.0], ["你", "好"], [[70, 95], [95, 120]]),
    ],
)
def test_ts_prediction_times_every_token_when_last_frame_owes_fires(alphas, tokens, expected):
    alphas = torch.tensor(alphas)
    peaks = cif_wo_hidden(alphas.unsqueeze(0), threshold=1.0 - 1e-4)[0]

    _, timestamp = ts_prediction_lfr6_standard(alphas, peaks, list(tokens))

    assert timestamp == expected
    assert sentence_postprocess(list(tokens), timestamp)[1] == expected


def test_ts_prediction_eos_only_returns_empty():
    alphas = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    peaks = alphas.clone()

    res_txt, timestamp = ts_prediction_lfr6_standard(alphas, peaks, ["</s>"])

    assert res_txt == ""
    assert timestamp == []


def test_ts_prediction_does_not_mutate_input_alphas():
    alphas = torch.tensor([0.1, 0.2, 0.3, 0.4])
    expected_alphas = alphas.clone()
    peaks = torch.zeros_like(alphas)

    ts_prediction_lfr6_standard(alphas, peaks, ["你", "好"])

    assert torch.equal(alphas, expected_alphas)


def test_ts_prediction_handles_zero_sum_alphas():
    alphas = torch.zeros(6)
    peaks = torch.zeros(6)

    _, timestamp = ts_prediction_lfr6_standard(alphas, peaks, ["你", "好"])

    assert timestamp == [[0, 60], [60, 120]]


def test_ts_prediction_caps_excess_cif_fires():
    # With threshold = 1.0 - 1e-4, scaling alphas to sum to 10001 yields 10002
    # fires (10001 / 0.9999 > 10002), exceeding len(char_list) + 1.
    alphas = torch.ones(10002)
    peaks = torch.zeros(10002)

    _, timestamp = ts_prediction_lfr6_standard(alphas, peaks, ["a"] * 10000)

    assert len(timestamp) == 10000


def test_ts_prediction_does_not_start_before_the_audio():
    # Speech from the first frame: the fire at frame 0 is shifted before the audio starts.
    alphas = torch.full((30,), 0.1)
    peaks = torch.zeros(30)
    peaks[[0, 10, 20]] = 1.0

    res_txt, timestamp = ts_prediction_lfr6_standard(alphas, peaks, ["a", "b"])

    assert timestamp == [[0, 170], [170, 485]]
    assert res_txt.startswith("a 0.000 ")


def test_ts_prediction_keeps_adjacent_first_fires_and_later_boundaries():
    peaks = torch.zeros(30)
    peaks[[0, 1, 2, 10]] = 1.0

    res_txt, timestamp = ts_prediction_lfr6_standard(peaks, peaks, ["a", "b", "c"])

    assert timestamp == [[0, 5], [5, 10], [10, 385]]
    assert res_txt.startswith("a 0.000 0.005;b 0.005 0.010;")


def test_ts_prediction_spreads_recomputed_fires_before_vad_offset():
    alphas = torch.tensor([0.9, 0.9, 0.2])
    peaks = cif_wo_hidden(alphas.unsqueeze(0), threshold=1.0 - 1e-4)[0]
    # Two fires for two tokens trigger rescaling, which fires at frames 0, 1 and 2.
    _, timestamp = ts_prediction_lfr6_standard(
        alphas, peaks, ["你", "好"], vad_offset=1000, upsample_rate=1
    )

    assert timestamp == [[1000, 1090], [1090, 1180]]


def test_ts_prediction_keeps_short_single_token_end_and_trailing_silence():
    peaks = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])

    _, timestamp = ts_prediction_lfr6_standard(peaks, peaks, ["嗯"])

    assert timestamp == [[0, 45]]


RUNTIME_TIMESTAMP_UTILS = {
    "onnx": "runtime/python/onnxruntime/funasr_onnx/utils/timestamp_utils.py",
    "torch": "runtime/python/libtorch/funasr_torch/utils/timestamp_utils.py",
}


@pytest.mark.parametrize("backend", RUNTIME_TIMESTAMP_UTILS)
@pytest.mark.parametrize(
    "fires, tokens, begin_time, expected",
    [
        ([0, 10, 20], ["a", "b"], 0.0, [[0, 170], [170, 485]]),
        ([0, 1, 2, 10], ["a", "b", "c"], 0.0, [[0, 5], [5, 10], [10, 385]]),
        ([0, 10, 20], ["a", "b"], 3000.0, [[3000, 3170], [3170, 3485]]),
    ],
)
def test_runtime_timestamps_do_not_start_before_the_audio(
    backend, fires, tokens, begin_time, expected
):
    path = Path(__file__).resolve().parents[1] / RUNTIME_TIMESTAMP_UTILS[backend]
    spec = importlib.util.spec_from_file_location(f"{backend}_timestamp_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    peaks = torch.zeros(30)
    peaks[fires] = 1.0

    _, timestamp = module.time_stamp_lfr6_onnx(
        peaks.numpy() if backend == "onnx" else peaks, list(tokens), begin_time=begin_time
    )

    assert timestamp == expected


@pytest.mark.parametrize("backend", RUNTIME_TIMESTAMP_UTILS)
@pytest.mark.parametrize(
    "alphas, tokens",
    [
        ([0.25] * 40, ["a", "b", "c"]),  # 10 peaks, most tokens were removed
        ([0.2] * 10 + [2.0], ["a", "b", "c"]),  # the last frame has to fire twice
        ([0.0] * 20, ["a", "b", "c"]),
        ([float("nan")] + [0.0] * 19, ["a", "b", "c"]),
        ([float("inf")] + [0.0] * 19, ["a", "b", "c"]),
    ],
)
def test_runtime_timestamps_match_the_sdk_when_peaks_do_not_fit(backend, alphas, tokens):
    path = Path(__file__).resolve().parents[1] / RUNTIME_TIMESTAMP_UTILS[backend]
    spec = importlib.util.spec_from_file_location(f"{backend}_timestamp_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    alphas = torch.tensor(alphas)
    peaks = cif_wo_hidden(alphas.unsqueeze(0), threshold=1.0 - 1e-4)[0]

    _, timestamp = module.time_stamp_lfr6_onnx(peaks, list(tokens), us_alphas=alphas)

    _, expected = ts_prediction_lfr6_standard(alphas, peaks, list(tokens))
    assert timestamp == expected
