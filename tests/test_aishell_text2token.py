import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AishellText2TokenTest(unittest.TestCase):
    def test_blank_symbol_lines_are_ignored(self):
        aishell = Path(__file__).resolve().parents[1] / "examples" / "aishell"
        with tempfile.TemporaryDirectory() as tmpdir:
            symbols = Path(tmpdir) / "symbols"
            symbols.write_text("<NOISE>\n\n \t\n", encoding="utf-8")
            for recipe in ("paraformer", "e_paraformer"):
                with self.subTest(recipe=recipe):
                    script = aishell / recipe / "utils" / "text2token.py"
                    result = subprocess.run(
                        [sys.executable, script, "-s", "1", "--non-lang-syms", symbols],
                        input="utt 가<NOISE>나다\n",
                        encoding="utf-8",
                        capture_output=True,
                        timeout=2,
                        check=True,
                    )
                    self.assertEqual(result.stdout, "utt 가 <NOISE> 나 다\n")
