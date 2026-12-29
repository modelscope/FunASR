# 用 FastRTC 给麦克风语音加字幕

[English](README.md)

在浏览器里说话，每次停顿后会出现一行文字。SenseVoiceSmall 支持普通话、粤语、英语、日语和韩语，在启动 Python 的机器上使用 CPU 推理，无需语音 API 密钥。

## 先试一段录音

建议使用新的 Python 3.11 或 3.12 环境，在 FunASR 仓库的 `examples/fastrtc` 目录运行。

```bash
python -m pip install -r requirements.txt
python app.py --file ../../web-pages/product-site/assets/audio/speech-sample.wav
```

终端应显示「欢迎大家来体验达摩院推出的语音识别模型。」文件模式直接识别一条短录音，跳过麦克风和停顿检测。首次运行会从 ModelScope 下载 SenseVoiceSmall。已有本地权重时可加 `--model /path/to/SenseVoiceSmall`。

## 使用麦克风

```bash
python app.py
```

打开终端显示的本地网址，允许使用麦克风后开始说话。首次启动还会从 Hugging Face 下载 Silero VAD。FastRTC 通过 WebRTC 把音频传给 Python 进程，在停顿时或连续说满 30 秒时转写。切分位置不同，识别结果也可能不同。远程浏览器需要 HTTPS，部分网络还需要 TURN 服务器。

已有 [FastRTC 应用](https://fastrtc.org/speech_to_text_gallery/)时，可以从 `app.py` 导入 `SenseVoiceSTT`，在启动时创建一个实例，调用 `recognizer.stt((rate, samples))`。输入为单声道或通道在前的 NumPy 数组，支持 `int16` 和 `float32`。适配器会混成单声道、重采样至 16 kHz，并去掉声音事件等标记。

## 可选实验：给说话人更多时间

如果用户常在句中停顿，可以用 [Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples/tasks/turn_completion) 判断话轮是否结束。权重采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，**限非商业用途**。基础字幕示例无需安装或下载 Jev。

在已安装 Git 的 Linux 环境中，从源码安装带有通用话轮判断接口的 SDK，另需下载约 1.73 GiB 权重。

```bash
python -m pip install 'qwen-audio-jev[hf] @ git+https://github.com/QwenAudio/Qwen-Audio-Jev.git'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --local-dir checkpoints/jev-tiny
python jev.py --checkpoint checkpoints/jev-tiny
```

首次检测到停顿时，Jev 通过临时 WAV 文件判断最近最多 8 秒的语音。说完的概率低于 0.5 时，最多再等两个静音窗口，默认约 1.2 秒，推理耗时另计。期间继续说话会保留前半句，直到下次停顿或达到 30 秒上限。长停顿仍可能拆句。其他会话正在使用 Jev 时，当前会话沿用 FastRTC 的停顿判断。请用自己的对话录音评估延迟和断句效果。
