# Local SenseVoice transcription in SpeechRecognition

Keep your existing `Recognizer`, microphone or `AudioFile`. This optional FunASR plugin adds `recognize_funasr(audio)` through the [experimental plugin loader](https://github.com/Uberi/speech_recognition/tree/master/examples/dummy_recognizer) introduced in SpeechRecognition 3.19.0. Audio stays on your machine. No HTTP server or API key is needed.

[English walkthrough](https://www.funasr.com/en/docs/community.html#speechrecognition) · [中文快速上手](https://www.funasr.com/docs/community.html#speechrecognition)

## Try a short WAV

From the FunASR repository root in a Python 3.10+ virtual environment, run the following command. For a specific CPU or GPU build, install [matching PyTorch and TorchAudio packages](https://pytorch.org/get-started/locally/) first.

```bash
python -m pip install ./examples/speech_recognition
```

Only load plugins in a trusted environment. Call the loader once at startup. It imports **all** installed SpeechRecognition plugins. This plugin waits until the first transcription to load the model.

```python
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

load_recognizer_plugins()
r = sr.Recognizer()
with sr.AudioFile("web-pages/product-site/assets/audio/speech-sample.wav") as source:
    audio = r.record(source)
print(r.recognize_funasr(audio))
```

The sample gives a transcript like `欢迎大家来体验达摩院推出的语音识别模型。` Punctuation may vary. Replace the file path with your own WAV, or pass the `AudioData` returned by `r.listen(source)`.

## Use offline

The first call downloads [SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall) from ModelScope unless already cached. For offline machines, copy the complete model directory in advance and pass it explicitly.

```python
text = r.recognize_funasr(audio, model="/models/SenseVoiceSmall", language="yue")
```

- The defaults are `device="cpu"`, `language="auto"` and `use_itn=True`. To specify a language, choose `zh`, `yue`, `en`, `ja` or `ko`. Use `use_itn=False` to disable inverse text normalization.
- Each call transcribes one utterance and returns plain text without language or event tags. Empty audio or an empty transcript raises `sr.UnknownValueError`. Split long recordings into utterances first.
- Calls share the most recently loaded model and device in the process. Inference runs one call at a time, including background callbacks.
- If the method is missing, check the active Python environment, the installed plugin and the startup call. Run `python -I examples/speech_recognition/check_plugin.py` to check plugin discovery and audio conversion without downloading weights.
