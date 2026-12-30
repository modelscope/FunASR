"""FunASR must import on Python 3.12+, where distutils is no longer in the standard library."""

import ast
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_models_are_registered_without_distutils():
    code = """
import importlib.abc
import json
import sys

class BlockDistutils(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "distutils" or fullname.startswith("distutils."):
            raise ModuleNotFoundError("No module named 'distutils'")

for name in [name for name in sys.modules if name.split(".")[0] == "distutils"]:
    del sys.modules[name]
sys.meta_path.insert(0, BlockDistutils())

import funasr
from funasr import AutoModel
from funasr.register import tables

errors = {name: error for name, error in funasr.get_import_errors().items() if "distutils" in error}
print(json.dumps({"errors": errors, "models": list(tables.model_classes)}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    imported = json.loads(result.stdout.splitlines()[-1])
    assert imported["errors"] == {}
    # paraformer-zh, ct-punc and cam++
    assert {"SeacoParaformer", "CTTransformer", "CAMPPlus"} <= set(imported["models"])


def test_no_module_imports_distutils():
    """Also covers the modules that the test above cannot import for another reason."""
    found = []
    for path in sorted((ROOT / "funasr").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(name.split(".")[0] == "distutils" for name in names):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert found == []
