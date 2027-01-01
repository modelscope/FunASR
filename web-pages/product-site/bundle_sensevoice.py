"""Package the pinned SenseVoice browser client for the FunASR static site.

Run after preparing its web/assets directory. No network or executable
third-party build hooks are needed here. Keep model files out of Git.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

REVISION = "3192b5235d753c00cc8b5a67aa10e8656ce7b0f3"
LOCK = Path(__file__).with_name("sensevoice-files.json")
STATIC = "/assets/sensevoice/"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected SenseVoice source near {before!r}")
    return text.replace(before, after)


def module(name, text):
    # Some static hosts only serve .js with the JavaScript MIME type.
    # Keep the ONNX Runtime distribution unmodified and point it to the
    # renamed entry explicitly. Load WASM bytes even on octet-stream hosts.
    text = text.replace(".mjs'", ".js'")
    if name == "platform.mjs":
        return replace_once(text, "fetch(path)", "fetch(new URL(path, import.meta.url))")
    if name == "model.mjs":
        return replace_once(
            text,
            "ort.env.wasm.wasmPaths = new URL('./assets/', import.meta.url).href;",
            """const glue = new URL('./assets/ort-wasm-simd-threaded.js', import.meta.url);
  const wasm = await fetch(new URL('./assets/ort-wasm-simd-threaded.wasm', import.meta.url));
  if (!wasm.ok) throw new Error('asset');
  ort.env.wasm.wasmPaths = { mjs: glue.href };
  ort.env.wasm.wasmBinary = await wasm.arrayBuffer();""",
        )
    return text


def page(text, prefix):
    text = replace_once(text, 'href="data:,"', 'href="/favicon.ico"')
    text = replace_once(text, 'src="./app.mjs"', f'src="{prefix}app.js"')
    text = replace_once(text, 'href="./style.css"', f'href="{prefix}style.css"')
    text = text.replace('href="./assets/', f'href="{prefix}assets/')
    text = text.replace(" https://*.hf.co", "")
    # Use the site's existing repository redirect and keep the source links.
    text = text.replace('href="https://github.com/QwenAudio/SenseVoice"', 'href="/go/sensevoice"')
    text = replace_once(
        text, '<link rel="icon"',
        '<link rel="canonical" href="https://www.funasr.com/tools/sensevoice/">\n'
        '  <link rel="icon"',
    )
    return replace_once(
        text, "<footer>",
        '<footer>\n  <a href="/" data-zh="FunASR 首页">FunASR home</a>\n'
        f'  <a href="{prefix}LICENSE.txt" data-zh="代码许可">Code license</a>',
    )


def build(source, output):
    files = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, expected in files.items():
        path = source / name
        if path.resolve() != path or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Expected SenseVoice {REVISION} with prepared assets. Check {name}")
    # Derive the URL from all shipped scripts, clips and runtime bytes, so
    # browsers never combine an old worker with new modules.
    scripts = {}
    for name in files:
        path = Path(name)
        if path.parent == Path("web") and path.suffix == ".mjs":
            scripts[name] = module(path.name, (source / name).read_text(encoding="utf-8"))
    signature = json.dumps([files, scripts], sort_keys=True).encode()
    prefix = STATIC + hashlib.sha256(signature).hexdigest()[:16] + "/"
    html = page((source / "web/index.html").read_text(encoding="utf-8"), prefix)
    target = output / prefix.lstrip("/")
    entry = output / "tools/sensevoice"
    if target.exists() or entry.exists():
        raise FileExistsError("Use a fresh build directory")
    target.mkdir(parents=True)
    for name in files:
        if name == "web/index.html":
            continue
        relative = "LICENSE.txt" if name == "LICENSE" else name.removeprefix("web/")
        dest = target / relative
        if dest.suffix == ".mjs":
            dest = dest.with_suffix(".js")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name in scripts:
            dest.write_bytes(scripts[name].encode("utf-8"))
        else:
            shutil.copyfile(source / name, dest)
    entry.mkdir(parents=True)
    (entry / "index.html").write_bytes(html.encode("utf-8"))
    return prefix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared SenseVoice checkout")
    parser.add_argument("output", type=Path, help="Fresh static site build directory")
    args = parser.parse_args()
    print(build(args.source.resolve(), args.output.resolve()))
