# Local dictation in Opensky

[简体中文](#中文)

Use [Opensky](https://github.com/saadkamal/opensky) with its custom local Whisper server setting. [This adapter](opensky.py) runs SenseVoiceSmall and speech detection on your CPU. It handles recorded commands and returns text. It does not control the desktop or replace the chat model.

## Start the local service

From the current FunASR checkout in a Python environment with PyTorch and matching torchaudio installed, run these commands.

```sh
python -m pip install -e . fastapi uvicorn python-multipart
python examples/openai_api/opensky.py
```

Wait for first-run model downloads and the listener on `127.0.0.1:8178`. Check the service from another terminal with a short WAV. Silence should give `{"text":""}`.

```sh
curl -fsS http://127.0.0.1:8178/health
curl -fsS http://127.0.0.1:8178/inference -F file=@command.wav -F language=auto
```

## Connect Opensky

Fully quit Opensky. Launch its executable with `OPENSKY_WHISPER_PORT=8178` in the app's environment so it skips the bundled engine. Replace the sample path with your installed executable.

```sh
# Linux
OPENSKY_WHISPER_PORT=8178 /path/to/Opensky
```

```powershell
# Windows PowerShell
$env:OPENSKY_WHISPER_PORT = "8178"
& "C:\path\to\Opensky.exe"
```

Use a text connection that sends speech to local Whisper. Choose **Automatic** for Cantonese or mixed speech, or choose Chinese for Mandarin. If the port is busy, set the same unused port in **both** terminals before starting either process. To revert, quit both and reopen Opensky without the variable.

The adapter accepts `json` and `verbose_json` requests, without Whisper confidence scores, prompt biasing or translation. Keep this unauthenticated example on loopback. The transcript may still go to your chosen chat service. The original JavaScript speech client was checked with Linux CPU and Python 3.12. Desktop microphone capture and Windows were not tested.

## 中文

在已安装 PyTorch 和配套 torchaudio 的 Python 环境中，进入最新版 FunASR 仓库根目录，执行[上面的两个启动命令](#start-the-local-service)。首次运行会下载 SenseVoiceSmall 和语音检测模型，等待本机 `127.0.0.1:8178` 开始监听。用一段短 WAV 检查，静音应返回空文本。

完全退出 Opensky，按[对应系统的命令](#connect-opensky)指定 `OPENSKY_WHISPER_PORT=8178`，替换为实际安装路径后启动。使用由本机 Whisper 处理语音的文本连接，普通话可选中文，粤语或混合语音选自动。端口冲突时，在两个终端分别设置相同的新端口再启动。退出服务和应用，然后不带该变量重启 Opensky，即可恢复原引擎。

这个示例只在本机 CPU 识别录完的短指令，没有鉴权，请勿对外开放。它不提供 Whisper 置信度、提示词干预或翻译。识别结果仍可能发送到所选对话服务。已在 Linux、Python 3.12 上验证原版语音客户端，未测试桌面麦克风或 Windows。
