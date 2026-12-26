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
3. **不要勾选 Word-level timings（逐词时间）**。在 **Export** 中勾选 **SRT**，点击 **Run**。也可同时勾选 **VTT** 和 **TXT**。
4. 在视频所在目录查看导出的文件。播放视频核对字幕起止时间。SenseVoice 只返回文本时，服务会按音频时长和文本长度估算时间轴，一条字幕可能跨过停顿。

**请求成功但字幕为空？** 取消勾选 **Word-level timings** 后重新运行。这条 SenseVoice 路径没有逐词时间，[Buzz 1.4.5 文件转写模块](https://github.com/chidiwilliams/buzz/blob/v1.4.5/buzz/transcriber/openai_whisper_api_file_transcriber.py#L193-L285) 在逐词模式下可能跳过所有片段。

**验证范围。** 在 Linux 上运行 Buzz 1.4.5 的文件转写和导出模块，连接使用 CPU 的 FunASR 1.4.30。两段 MP4（5.6 秒和 14.3 秒）均生成 SRT、VTT 和 TXT。开启逐词时间后，较长视频的 SRT 为空。测试覆盖文件处理和导出，未启动完整桌面应用。
