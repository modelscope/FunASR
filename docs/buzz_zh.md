[English](buzz.md) | [简体中文](buzz_zh.md)

# 用 Buzz 和 FunASR 在本机给视频生成字幕

在 [Buzz](https://github.com/chidiwilliams/buzz#installation) 中导入 MP4，直接导出 SRT 字幕。Buzz 会自动提取音频，交给同一台电脑上的 SenseVoice 转写。建议先试一段短视频，发布前核对文字和时间轴。

## 启动 CPU 服务

安装带 `ffprobe` 的 [FFmpeg](https://ffmpeg.org/download.html)。在已装好配套 PyTorch 和 torchaudio 的独立 Python 环境中运行以下命令。需要新建环境时可参考 [HTTP 服务安装说明](agent_integration_zh.md#http-服务)。

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

首次启动会下载 SenseVoice 和语音活动检测模型。保持终端开启，打开[健康检查页](http://127.0.0.1:8000/health)，确认 `models_loaded` 中有 `sensevoice`。

## 配置 Buzz

打开 **Preferences → General**（Linux 下从 **Help** 菜单进入）。这些设置对整个应用生效。如果平时使用云服务，用完后请恢复原配置。

| 界面字段 | 本机配置 |
| --- | --- |
| OpenAI base url | `http://127.0.0.1:8000/v1` |
| OpenAI API model | `sensevoice` |
| OpenAI API key | `local` |

导入视频前先核对地址。Buzz 会自动追加 `/audio/transcriptions`。本机服务不校验这个占位值，请保持监听 `127.0.0.1`，不要填写真实云服务密钥。

## 导出第一份字幕

1. 选择 **File → Import File…**，打开视频。
2. **Model** 选择 **OpenAI Whisper API**，**Task** 选择 **Transcribe**，**Language** 选择 **Detect Language**。如果导入窗口提示填写 API key，填 `local`。
3. 先不勾选 **Word-level timings（逐词时间）**，按语音段导出更方便阅读。在 **Export** 中勾选 **SRT**，点击 **Run**。也可同时勾选 **VTT** 和 **TXT**。
4. 播放视频，核对字幕起止时间。当前源码版会优先使用语音活动检测给出的分段。只有文本时，服务会按音频时长和文本长度估算时间轴，一条字幕可能跨过停顿。

<a id="buzz-word-timings"></a>
## Word-level timings 逐词时间与空字幕排查

**请求成功但 SRT 为空**时，取消勾选 **Word-level timings**，重新导入视频。使用 FunASR 1.5.0 安装包时，[Buzz 1.4.5 文件转写模块](https://github.com/chidiwilliams/buzz/blob/v1.4.5/buzz/transcriber/openai_whisper_api_file_transcriber.py#L193-L285) 可能收到转写文本，却没有带时间的字词可供导出。

**需要逐词时间时**，先停止旧服务，确认已安装 Git。在同一 Python 环境中安装当前源码版并重启服务，再勾选 **Word-level timings**，重新导入视频。

```bash
python -m pip install -U "funasr @ git+https://github.com/modelscope/FunASR.git" fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

也可以准备一段名为 `speech.wav` 的短录音，在另一个终端检查接口。

```bash
curl -sS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F 'file=@speech.wav' -F model=sensevoice \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

Buzz 只请求 `word`，响应顶层的 `words` 包含整段录音的对齐结果，此时省略 `segments`。若还需要分段的 `segments[].words`，在命令末尾追加 `-F 'timestamp_granularities[]=segment'`。每项有 `word`、`start` 和 `end`，时间单位为秒，从文件开头算起。SenseVoice 按模型识别单元对齐，中文常为单字。这类短字幕适合剪辑定位。日常观看建议按语音段导出。若对齐不完整，服务会返回 HTTP 422，取消勾选逐词时间后重试即可。

**验证范围**覆盖 Linux CPU 上的 Buzz 1.4.5 文件转写和导出模块。使用源码版时，两段 MP4（5.6 秒和 14.3 秒）在逐词时间开启和关闭时都能导出 SRT、VTT 和 TXT。未启动完整桌面应用。
