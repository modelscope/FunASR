import subprocess
import sys
from pathlib import Path


def test_proce_text_splits_characters_after_tab(tmp_path):
    script = Path(__file__).resolve().parents[1] / "runtime/python/utils/proce_text.py"
    source = tmp_path / "text"
    output = tmp_path / "text.proc"
    source.write_text("utt1\t오늘 날씨\nutt2 오늘 날씨\nutt3\t한글\n", encoding="utf-8")

    subprocess.run([sys.executable, script, source, output], check=True)

    assert output.read_text(encoding="utf-8") == "utt1 오 늘 날 씨\nutt2 오 늘 날 씨\nutt3 한 글\n"
