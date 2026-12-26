import pytest

from funasr.bin.tokenize_text import main


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], "한 글"),
        (["--space_symbol", "|"], "한 | 글"),
        (["--space_symbol", "<space>"], "한 <space> 글"),
    ],
)
def test_char_space_symbol(tmp_path, options, expected):
    source = tmp_path / "text"
    output = tmp_path / "tokens"
    source.write_text("한 글\n", encoding="utf-8")

    main(["-i", str(source), "-o", str(output), "-t", "char", *options])

    assert output.read_text(encoding="utf-8") == expected + "\n"
