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

Replace the recording name and use a new output name each time. Omit `--srt FILE` for plain text. WAV, MP3 and FLAC work directly. M4A, AAC, Ogg, Opus, WebM, MP4, MOV and MKV require FFmpeg. For these formats FFmpeg selects one audio stream. If it reports an error, the script stops before saving a partial transcript. Check the original file or finish copying it and retry. The offline option refuses network downloads. To remove this installation, first save your recordings and subtitles elsewhere, then remove the extracted folder.

### Build the runtime locally

If the release does not support your system, start in an empty directory with Git, CMake and a C++17 compiler. The build fetches llama.cpp. The last line runs the sample in the source tree.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/modelscope/FunASR.git &&
git -C FunASR sparse-checkout set runtime/llama.cpp &&
cd FunASR/runtime/llama.cpp &&
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release &&
cmake --build build --target llama-funasr-sensevoice -j 2 &&
bash transcribe.sh --binary ./build/bin/llama-funasr-sensevoice
```

Pass `--binary ./build/bin/llama-funasr-sensevoice` on each call, including `--offline` and `--serve`. Only use an executable you trust. This skips the prebuilt runtime download and its platform checks. Both model files still go through SHA-256 verification.

### Use a desktop app on the same computer

After the sample works, start a local server in the same folder. Only this
mode needs Python 3.10 or later as `python3`. It uses the standard library.

```bash
bash transcribe.sh --offline --serve
```

In OpenWhispr, go to **Settings → Speech to Text → Note Recording → Self-Hosted**.
Set **Base URL** to `http://127.0.0.1:8000/v1`, **Model** to `sensevoice` and
**Language** to **Auto**. Leave the key empty. Keep the terminal open during
recording. This also works for clients that upload a file to the transcription
endpoint. The server transcribes each upload separately. It has no sign-in
and listens only on this computer. Use it on a trusted machine.

To check the connection and request subtitles, open another terminal in the
folder and run these commands. Expect the model ID `sensevoice` and a cue
containing the sample transcript.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=sensevoice -F file=@sample.wav -F response_format=srt
```

For timed JSON, replace `response_format=srt` with `response_format=verbose_json`.
Each item in `segments` gives the subtitle text and its `start` and `end`
in seconds. The server uses the same speech intervals as the SRT output.
A pause can separate two cues. A silent file can return an empty array.
Word timings are unavailable. If an older starter rejects the format, update
`server/funasr_gguf_server.py` from the new ZIP and restart the server.
Keep the existing runtime and model cache.

Choose `text` for plain text or omit `response_format` for JSON. The HTTP
endpoint accepts WAV, MP3 and FLAC. Use the command-line mode for other
formats with FFmpeg. If port 8000 is busy, append `--port 8001` when starting
the server and change the port in your app and the checks above. Press
**Ctrl+C** in the server terminal to stop.

[Model license](https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md) · [Runtime release](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6)

## Linux 和 Apple 芯片 Mac 本地转写

将文件夹完整解压到可写、可执行、支持硬链接的本地磁盘。需要 Bash、tar、curl 和 sha256sum 或 shasum。Linux x64、arm64 需要 glibc 2.38 以上、提供 GLIBCXX_3.4.29 的 libstdc++ 和 libgomp。Apple 芯片版面向 macOS 26 及以上系统。旧系统可以[从源码构建](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp)，也可以[在浏览器本机转写](https://www.funasr.com/tools/sensevoice/?lang=zh)。

在解压后的文件夹打开终端，查看脚本后运行 `bash transcribe.sh --hub modelscope`。首次从 GitHub 下载 CPU 运行包，从 ModelScope 下载两份模型文件，共约 264 MB。省略 `--hub modelscope` 时从 Hugging Face 下载模型。每次运行均核对 SHA-256。遇到校验失败，将提示的文件移出 `funasr-cache` 后联网重试。音频始终在本机处理。

样音预期输出为“我想问我在滨海新区有房。” 成功后可断网运行 `bash transcribe.sh --offline --srt sample.srt`。换自己的录音时，在末尾加上音频文件路径，并为字幕指定新文件名。已有文件不会被覆盖。WAV、MP3、FLAC 可直接使用。M4A、AAC、Ogg、Opus、WebM、MP4、MOV 和 MKV 需要 FFmpeg。以上转码格式只处理 FFmpeg 自动选择的一条音轨。若 FFmpeg 报错，脚本会停止并提示检查录音。请先确认文件已传输完整，再重试。

### 在本机构建运行时

如果预编译版不支持当前系统，请先备好 Git、CMake 和支持 C++17 的编译器。在空目录运行以下命令。构建时会下载 llama.cpp，最后一步运行源码中的样音。

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/modelscope/FunASR.git &&
git -C FunASR sparse-checkout set runtime/llama.cpp &&
cd FunASR/runtime/llama.cpp &&
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release &&
cmake --build build --target llama-funasr-sensevoice -j 2 &&
bash transcribe.sh --binary ./build/bin/llama-funasr-sensevoice --hub modelscope
```

后续每次转写、离线使用或启动服务都要带上 `--binary ./build/bin/llama-funasr-sensevoice`。仅使用可信的程序。指定本机程序后会跳过预编译包下载及其系统版本检查，两个模型文件仍会校验 SHA-256。

### 接入本机会议录音

样音成功后，在同一目录运行 `bash transcribe.sh --offline --serve`。仅服务模式需要 Python 3.10 及以上版本，命令名为 `python3`，无需安装额外的包。

在 OpenWhispr 的 Settings → Speech to Text → Note Recording 中选择 Self-Hosted。服务地址填 `http://127.0.0.1:8000/v1`，模型填 `sensevoice`，语言选 Auto，密钥留空。录音期间保持终端开启。服务仅监听本机，没有登录验证，请在可信电脑上使用。每次上传单独转写，支持 WAV、MP3 和 FLAC。其他格式请使用上面的命令行方式搭配 FFmpeg。

字幕工具需要分段时间时，把上方请求中的 `response_format=srt` 换成 `response_format=verbose_json`。返回的 `segments` 数组包含每段的 `text`、`start` 和 `end`，时间单位为秒，来源与 SRT 一致。静音时数组可能为空，不提供逐词时间。旧版如提示格式不支持，从新压缩包中更新 `server/funasr_gguf_server.py` 并重启服务即可，保留现有模型和程序缓存。

在同一目录另开一个终端，运行上面的两条 curl 命令，应依次看到模型名和样音字幕。将 `srt` 改为 `text` 返回纯文本，省略 `response_format` 返回 JSON。端口被占用时，可在启动命令后加 `--port 8001` 并同步修改客户端和测试命令的端口。在服务终端按 Ctrl+C 停止。
