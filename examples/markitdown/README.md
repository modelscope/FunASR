# Local audio transcripts in Microsoft MarkItDown

This optional [MarkItDown plugin](https://github.com/microsoft/markitdown#plugins) writes a Markdown paragraph for each speech segment. SenseVoiceSmall recognizes Mandarin, Cantonese, English, Japanese and Korean on CPU. FSMN-VAD provides approximate segment starts in minutes and seconds. It does not identify speakers or align individual words.

In a fresh Python 3.10+ virtual environment, install from this directory and check that `funasr` appears in the plugin list. Download [the sample WAV](../../web-pages/product-site/assets/audio/speech-sample.wav) or replace the filename with your recording.

```bash
python -m pip install .
markitdown --list-plugins
markitdown --use-plugins speech-sample.wav -o notes.md
```

Look for this text in `notes.md` when using the sample.

```markdown
### Audio Transcript

**00:00** 欢迎大家来体验达摩院推出的语音识别模型。
```

- WAV, MP3, M4A, MP4 and FLAC are supported. PyAV decodes the first audio track and resamples it to mono 16 kHz in memory. Split recordings longer than 30 minutes before conversion. This converter replaces the standard audio output and omits file metadata.
- The first run downloads `iic/SenseVoiceSmall` and `fsmn-vad` from ModelScope unless already cached. Subsequent conversions in a Python process reuse the loaded models.
- The CLI enables **all** installed plugins. Without this plugin, the standard audio converter may send audio to an online service. Use the isolated setup below if you need to rule out other converters.
- An accepted file that fails to decode or transcribe returns a **Local transcription failed** heading and logs the error. MarkItDown would otherwise try another converter. Check the heading in batch jobs, even on a successful exit. Silence yields `[No speech detected]`. A duration violation raises `ResourceLimitExceeded`.

## Local files only

Use trusted local weights. Set `FUNASR_MARKITDOWN_MODEL` to a SenseVoiceSmall directory and `FUNASR_MARKITDOWN_VAD` to an FSMN-VAD directory. This example loads only the FunASR converter. It uses a local stream and disables built-ins and plugin discovery.

```python
import os
from pathlib import Path

from markitdown import MarkItDown, StreamInfo
from markitdown_funasr import register_converters

for name in ("FUNASR_MARKITDOWN_MODEL", "FUNASR_MARKITDOWN_VAD"):
    if not Path(os.environ[name]).is_dir():
        raise FileNotFoundError(name)

reader = MarkItDown(enable_builtins=False, enable_plugins=False)
register_converters(reader)
path = Path("speech-sample.wav")
with path.open("rb") as audio:
    result = reader.convert_stream(audio, stream_info=StreamInfo(extension=path.suffix))
if not result.markdown.startswith("### Audio Transcript"):
    raise RuntimeError(result.markdown)
print(result.markdown)
```

Run `python -I check_plugin.py` after installation for a lightweight check that uses real WAV decoding with a stand-in recognizer and requires no model downloads.
