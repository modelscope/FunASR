# SenseVoice 离线版下载

<span id="offline-download" style="scroll-margin-top:90px"></span>**[下载离线包（ZIP，245 MB）](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip)** · [SHA-256 校验文件](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip.sha256)

[观看 24 秒静音实录](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.mp4) · 从断网转写到保存和重新打开 SRT。已剪去 6.44 秒的模型加载时间。

<video id="offline-demo" controls muted playsinline preload="none"
       aria-label="SenseVoice 断网转写、导出和重新打开 SRT 字幕"
       src="https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.mp4"
       poster="https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.png"
       style="display:block;width:100%;aspect-ratio:16/9;border-radius:12px;scroll-margin-top:90px"></video>

[试改 9 秒样片字幕](https://funaudiollm-sensevoice-web.static.hf.space/?demo=video&lang=zh) · [校对已有字幕](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit&lang=zh) · [SenseVoice 源码](https://github.com/QwenAudio/SenseVoice/tree/main/web/portable)

两个在线编辑入口都无需下载模型，文件留在浏览器中。

下载一次，断网后也能转写录音、生成字幕。离线包内含模型和示例录音，文件留在本机。只需支持 WebAssembly SIMD 的新版桌面浏览器，无需安装 Python 或启动服务器。

如果下载中断，请保留未下载完的 ZIP，在浏览器下载记录中选择「继续」（若有），完成后核对 SHA-256。

## 断网试用示例录音

1. 完整解压 ZIP，保留 `index.html` 旁边的 `data` 和 `assets` 文件夹。
2. 断开网络，用浏览器打开 `SenseVoice-Offline/index.html`。点击 **中文** 或 **English** 切换语言。
3. 点击 **转写示例**。首次运行会从本机加载模型，随后应显示这句普通话转写结果。

```text
我想问我在滨海新区有房。
```

如果模型加载失败，请重新完整解压，再打开解压目录里的网页。直接在压缩包内预览无法加载模型。

## 将自己的录音转成字幕

点击 **选择文件**，选择 WAV 或 MP3，再点击 **开始转写**。录音时长为 **0.25 秒至 5 分钟**，大小不超过 **32 MB**。其他音视频格式能否转写取决于浏览器的解码能力。

核对文字和时间后，点击 **下载 SRT**、**下载 VTT** 或 **下载 TXT**。请在切换文件或关闭页面前保存结果。

## 校对已有的 SRT 或 WebVTT 字幕

点击 **校对已有的 SRT 或 VTT 字幕**，再点击 **打开字幕**。请选择不带样式的 UTF-8 纯文本字幕，最大 1 MB，最多 2,000 条。需要对照原片时，点击 **添加音视频**，仅播放，无需重新转写，也不受转写时长和大小限制。

点击 **修改文字**，校对后选择 **应用修改**。点击 **下载 SRT** 或 **下载 VTT**，新文件名会加上 `-edited`。

## 浏览器支持与其他版本

已在 Linux 上用 Chrome 和 Chromium 完全断网实测，通过 `file://` 打开本地网页。macOS 和 Windows 尚未实机验证。

- [打开 SenseVoice 联网版](https://funaudiollm-sensevoice-web.static.hf.space/?lang=zh)，免解压，转写时浏览器会下载模型。
- [下载 Windows 10/11 x64 客户端](https://www.funasr.com/deploy/llama-cpp.html#windows-subtitles)，运行 `FunASR.exe`。
