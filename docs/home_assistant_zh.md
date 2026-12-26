[English](./home_assistant.md) | [简体中文](./home_assistant_zh.md)

# 在 Home Assistant Assist 中使用本地语音识别

通过 [Wyoming Faster Whisper](https://github.com/OHF-Voice/wyoming-faster-whisper) 的 FunASR 后端接入 [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice)。下面两种方式**任选一种**，都只负责把语音转成文字。唤醒词、对话代理和语音合成可以沿用原有设置。

## Home Assistant OS

1. 在**设置 → 应用 → 安装应用**中安装 **Whisper**。如果 `stt_library` 里没有 `funasr`，请更新应用或使用下方 Linux 方案。
2. 在**配置**中只调整以下 [Whisper 选项](https://github.com/home-assistant/app-whisper/blob/main/whisper/DOCS.md)。示例使用普通话。粤语改为 `yue`，英语用 `en`，日语用 `ja`，韩语用 `ko`。

```yaml
stt_library: funasr
model: auto
language: zh
local_files_only: false
```

3. 保存后启动或重启应用。首次运行需等待模型下载完成。在**设置 → 设备与服务**中配置自动发现的 **Wyoming Protocol** 服务。
4. 跳到[在 Assist 中选择服务](#assist)。

## Linux CPU 服务

在具备 Python 3.12 的 Linux 主机上创建独立环境。先安装 CPU 版 PyTorch。[FunASR 可选依赖](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/pyproject.toml)会安装音频特征提取库，PyTorch 需要单独安装。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'wyoming-faster-whisper[funasr]'
python -c "from wyoming_faster_whisper.funasr_handler import FunASRTranscriber"

python -m wyoming_faster_whisper \
  --uri tcp://127.0.0.1:10300 \
  --data-dir "$HOME/.cache/wyoming-sensevoice" \
  --stt-library funasr --model auto --language auto --device cpu --debug
```

- 保持终端运行，确认日志里出现 `Selected stt-library 'funasr'` 和 `Ready`。该后端在 `--model auto` 下会选择 [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)。首次启动需要能下载模型，缓存完整后可加 `--local-files-only` 离线复用。
- 已有完整的本地模型目录时，可将 `--model auto` 替换为 `--model /path/to/SenseVoiceSmall --local-files-only`。请在路径中保留大小写一致的 `SenseVoice`，以便[适配器](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/funasr_handler.py)向模型传递指定的语言。自定义路径可能让服务列出更多语言，请从上面的五种语言中选择。
- 上面的命令只监听本机回环地址。如果 Home Assistant 在另一台主机或独立容器网络中运行，请把 `127.0.0.1` 换成它能访问的服务端内网地址。只允许 Home Assistant 访问 TCP 端口 `10300`。该接口没有认证和加密，去掉 `--debug` 后日志仍可能包含转写文本。
- 在**设置 → 设备与服务 → 添加集成**中选择 [Wyoming Protocol](https://www.home-assistant.io/integrations/wyoming/)，填写服务器主机名或 IP 地址以及端口 `10300`。

<a id="assist"></a>

## 在 Assist 中选择服务

在**设置 → 语音助手**中编辑或添加助手。在**语音转文字**中选择刚接入的 Wyoming 服务及识别语言。启用 FunASR 后，服务名称仍可能显示为 `faster-whisper`。适配器把 `zh-CN` 和 `zh-TW` 映射为普通话，把 `zh-HK` 映射为粤语。

保存后打开 Assist，用所选语言问一句“现在几点了？”，先核对识别文本。建议保留语音检测。测试中直接向识别服务发送两秒全静音音频时，曾收到 `我。` 这一转写结果。

<details>
<summary>可选检查：在接入 Assist 前用 WAV 文件验证 Linux 服务</summary>

将 [6 秒普通话样音](https://github.com/QwenAudio/SenseVoice/blob/main/runtime/llama.cpp/tests/sample.wav)保存为 `clip.wav`，放到包含 `.venv` 的目录。在该目录打开第二个终端，运行下面的代码。如果服务已经改为监听内网地址，请同步修改连接地址。

```bash
. .venv/bin/activate
python - <<'PY'
import asyncio
import wave
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient

async def main():
    async with AsyncTcpClient("127.0.0.1", 10300) as client:
        with wave.open("clip.wav", "rb") as wav:
            assert wav.getparams()[:3] == (1, 2, 16000), "Use mono 16-bit PCM at 16 kHz"
            await client.write_event(Transcribe(language="zh-CN").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            while data := wav.readframes(512):
                chunk = AudioChunk(rate=16000, width=2, channels=1, audio=data)
                await client.write_event(chunk.event())
            await client.write_event(AudioStop().event())
        while event := await client.read_event():
            if Transcript.is_type(event.type):
                print(Transcript.from_event(event).text)
                return
            if event.type == "error":
                raise RuntimeError(event.data)
        raise RuntimeError("Disconnected before transcript")

asyncio.run(asyncio.wait_for(main(), 60))
PY
```

这段样音的实测输出为 `我想问我在滨海新区有房。`。也可换成自己的短录音，使用 16 kHz、16 位 PCM 单声道 WAV，并相应修改 `language`。

</details>

**验证范围**　在 Linux x86-64 CPU 上，Wyoming 客户端将 SenseVoice 的五语示例分别发送到使用本地 SenseVoiceSmall 模型的服务，五段均返回文本。实测覆盖协议通信和语音转写。Home Assistant OS 步骤依据[官方接入指南](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/)及应用配置整理，未实测界面和麦克风。
