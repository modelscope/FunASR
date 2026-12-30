"""Build the browser tool from tiny fixtures without network or model files."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def packer():
    spec = importlib.util.spec_from_file_location("bundle_sensevoice", ROOT / "bundle_sensevoice.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path, packer, monkeypatch):
    root = tmp_path / "client"
    files = {
        "LICENSE": "MIT",
        "web/index.html": '<link rel="icon" href="data:,"><link href="./style.css">'
        '<script src="./app.mjs"></script><footer></footer>',
        "web/app.mjs": "import './platform.mjs';",
        "web/platform.mjs": "fetch(path)",
        "web/model.mjs": "ort.env.wasm.wasmPaths = new URL('./assets/', import.meta.url).href;",
        "web/assets/ort-wasm-simd-threaded.mjs": "/* unmodified.mjs */",
        "web/assets/model_quant.onnx": "test model",
        "web/style.css": "body {}",
    }
    lock = tmp_path / "files.json"
    hashes = {}
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
        hashes[name] = hashlib.sha256(content.encode()).hexdigest()
    lock.write_text(json.dumps(hashes))
    monkeypatch.setattr(packer, "LOCK", lock)
    return root


def test_static_paths_and_binary_runtime(packer, source, tmp_path):
    site = tmp_path / "site"
    prefix = packer.build(source, site)
    assert prefix == packer.build(source, tmp_path / "second")
    html = (site / "tools/sensevoice/index.html").read_text()
    assert f'src="{prefix}app.js"' in html
    assert f'href="{prefix}style.css"' in html
    assert 'href="/favicon.ico"' in html
    assets = site / prefix.lstrip("/")
    assert "import './platform.js'" in (assets / "app.js").read_text()
    assert "new URL(path, import.meta.url)" in (assets / "platform.js").read_text()
    assert "wasmBinary" in (assets / "model.js").read_text()
    assert (assets / "assets/ort-wasm-simd-threaded.js").read_text() == "/* unmodified.mjs */"
    assert (assets / "LICENSE.txt").read_text() == "MIT"
    with pytest.raises(FileExistsError):
        packer.build(source, site)


@pytest.mark.parametrize("path", ["web/app.mjs", "web/assets/model_quant.onnx", "LICENSE"])
def test_mismatched_input_leaves_no_output(packer, source, tmp_path, path):
    (source / path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Expected SenseVoice"):
        packer.build(source, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_publication_includes_model_and_runtime_notices(packer):
    hashes = json.loads(packer.LOCK.read_text())
    assert {"LICENSE", "web/assets/MODEL_LICENSE.md", "web/assets/ORT-LICENSE.txt",
            "web/assets/model_quant.onnx", "web/assets/ort-wasm-simd-threaded.wasm",
            "web/example/chapters.mp4", "web/example/chapters.webm"} <= hashes.keys()
    assert all(len(bytes.fromhex(value)) == 32 for value in hashes.values())
