# Microphone captions with FastRTC

[简体中文](README_zh.md)

Speak into a browser and get a line of text after each pause.
SenseVoiceSmall recognizes Mandarin, Cantonese, English, Japanese and Korean
on CPU. No speech API key is needed. The app runs on the machine where
you start Python.

## Try a recording

Use a fresh Python 3.11 or 3.12 environment. Run these commands from
`examples/fastrtc` in a FunASR checkout.

```bash
python -m pip install -r requirements.txt
python app.py --file ../../web-pages/product-site/assets/audio/speech-sample.wav
```

Look for `欢迎大家来体验达摩院推出的语音识别模型。` in the terminal.
File mode checks the recognizer on one short recording. It skips the
microphone and pause detector. The first run downloads SenseVoiceSmall
from ModelScope. To reuse a local checkpoint, add `--model /path/to/SenseVoiceSmall`.

## Use your microphone

```bash
python app.py
```

Open the local URL, grant microphone access and speak. The first start
also downloads Silero VAD from Hugging Face. FastRTC sends audio over WebRTC
to the Python process. Recognition starts at a pause or after 30 seconds of
continuous speech. A different cut can change the transcript. For a remote
browser, use HTTPS and check whether your network needs a TURN server.

To reuse the [FastRTC STT interface](https://fastrtc.org/speech_to_text_gallery/),
import `SenseVoiceSTT` from `app.py` and call `recognizer.stt((rate, samples))`
on an instance. Use mono or channels-first NumPy audio in `int16` or
`float32`. The adapter downmixes to mono, resamples to 16 kHz and removes
the model's audio event tags. Create the recognizer once at startup.

## Optional experiment with longer pauses

For speakers who pause mid-sentence, [Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples/tasks/turn_completion)
can wait before sending a turn to the recognizer. Its weights are for
**non-commercial use** under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The basic app above does not download or require Jev.

On Linux with Git, install the SDK from source for its shared turn completion
module. The checkpoint download is about 1.73 GiB.

```bash
python -m pip install 'qwen-audio-jev[hf] @ git+https://github.com/QwenAudio/Qwen-Audio-Jev.git'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --local-dir checkpoints/jev-tiny
python jev.py --checkpoint checkpoints/jev-tiny
```

On the first quiet window, Jev scores up to eight seconds of recent audio
using a temporary WAV. Below 0.5, the handler waits up to two more quiet
windows (about 1.2 seconds with the default settings), plus inference time.
If speech resumes, both phrases stay together until the next pause or the
30-second limit. A long pause can still split a sentence. If another session
is scoring, the handler uses FastRTC's usual pause decision. Evaluate this
trade-off on your own conversations.
