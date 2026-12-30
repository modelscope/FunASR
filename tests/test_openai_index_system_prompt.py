"""A chat manifest may leave out the system message; its turns must still be used."""

import json

import pytest

from funasr.datasets.openai_datasets.index_ds import OpenAIIndexDSJsonl

TURN = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]


@pytest.mark.parametrize("turns", [1, 2])
@pytest.mark.parametrize(
    "messages, prompt",
    [
        ([], "You are a helpful assistant."),
        ([{"role": "system", "content": "Transcribe."}], "Transcribe."),
    ],
)
def test_every_turn_has_a_system_prompt(tmp_path, turns, messages, prompt):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"messages": messages + TURN * turns}), encoding="utf-8")

    item = OpenAIIndexDSJsonl(str(path))[0]

    # The datasets zip these lists, so a missing system prompt dropped every turn.
    assert list(zip(item["system"], item["user"], item["assistant"])) == [
        (prompt, "question", "answer")
    ] * turns
