# Local transcription on Linux and Apple silicon

This starter uses [FunASR](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp) and [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) Q8 on CPU. Audio stays on this computer.

Extract the entire folder to a writable local filesystem that allows execution and hard links. Use Bash, tar, curl and sha256sum or shasum. The Linux x64 and arm64 v0.2.6 builds require glibc 2.38 or newer, libstdc++ with GLIBCXX_3.4.29 and libgomp. The Apple silicon build targets macOS 26 or newer. For older systems, [build from source](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp) or [use the browser app](https://www.funasr.com/tools/sensevoice/).

Open a terminal in the extracted folder. Review `transcribe.sh` and run the six-second sample.

```bash
bash transcribe.sh
```

Expect “我想问我在滨海新区有房。” The first run downloads the CPU runtime from GitHub and two model files from Hugging Face (about 264 MB total). For ModelScope use `bash transcribe.sh --hub modelscope` instead. SHA-256 checks run before each use. If a cached file is damaged, move only the reported file out of `funasr-cache` and retry online.

```bash
bash transcribe.sh --offline --srt sample.srt
bash transcribe.sh --offline --srt meeting.srt "my meeting.wav"
```

Replace the recording name and use a new output name each time. Omit `--srt FILE` for plain text. WAV, MP3 and FLAC work directly. M4A, AAC, Ogg, Opus, WebM and MP4 require local FFmpeg. Silence and decoding errors produce no subtitle file. The offline option refuses network downloads. To remove this installation, first save your recordings and subtitles elsewhere, then remove the extracted folder.

[Model license](https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md) · [Runtime release](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6)

## Linux 和 Apple 芯片 Mac 本地转写

将文件夹完整解压到可写、可执行、支持硬链接的本地磁盘。需要 Bash、tar、curl 和 sha256sum 或 shasum。Linux x64、arm64 需要 glibc 2.38 以上、提供 GLIBCXX_3.4.29 的 libstdc++ 和 libgomp。Apple 芯片版面向 macOS 26 及以上系统。旧系统可以[从源码构建](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp)，也可以[在浏览器本机转写](https://www.funasr.com/tools/sensevoice/?lang=zh)。

在解压后的文件夹打开终端，查看脚本后运行 `bash transcribe.sh --hub modelscope`。首次从 GitHub 下载 CPU 运行包，从 ModelScope 下载两份模型文件，共约 264 MB。省略 `--hub modelscope` 时从 Hugging Face 下载模型。每次运行均核对 SHA-256。遇到校验失败，将提示的文件移出 `funasr-cache` 后联网重试。音频始终在本机处理。

样音预期输出为“我想问我在滨海新区有房。” 成功后可断网运行 `bash transcribe.sh --offline --srt sample.srt`。换自己的录音时，在末尾加上音频文件路径，并为字幕指定新文件名。已有文件不会被覆盖。WAV、MP3、FLAC 可直接使用。M4A、AAC、Ogg、Opus、WebM 和 MP4 需本机安装 FFmpeg。静音或解码失败时不会生成空字幕。
