# Homepage speech sample

The audio is the public Chinese sample used by FunASR quickstart examples:
https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav

- Duration: 5.5466875 seconds.
- SHA256: a1bd32dc78493c123f9625a66deee562aed2895f53fbc39f2cca3be7e6f4f20f
- The homepage waveform is plotted from the actual sample, not generated speech.
- Model and sample rights remain with their respective owners; the repository's
  software license is not a separate license grant for third-party media.

## Jev turn detection clips

Pipecat AI and dataset contributors, [Smart Turn v3.2 training split](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The source WAV files in [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/535e912dbd7627b68d62085fe8ebfffcebbd6467/examples/tasks/turn_completion/audio_sources.json) were converted to 16 kHz mono PCM16. Each copy here appends 8,192 zero samples (512 ms) using the same transformation as [compare_pauses.py](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/535e912dbd7627b68d62085fe8ebfffcebbd6467/examples/tasks/turn_completion/compare_pauses.py).

| File | Sample | Dataset ID | Original WAV SHA-256 |
| --- | --- | --- | --- |
| jev-turn-a.wav | 4 | 2b70a961-3d38-40b3-bfbd-cddfa14e2ead | 813ba18035a576f00a056c7ecbdcbc33356887f455a66ac429478a56372cd777 |
| jev-turn-b.wav | 1 | 2e439ee8-6a67-4418-b98f-569e1fd9a885 | f6bcaeb0ba76bc35d427c45922a5081db67aa148e34771ab5862cb483daee9ea |
