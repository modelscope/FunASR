# FunASR Agent 集成

[English](agent_integration.md)

如果 Agent 要判断音频而不是转写文字，使用 [Jev 本地 Python 契约](../examples/qwen_audio_jev/README_zh.md#接到应用里)。按问题 ID 取结果，不要按 HTTP 转写响应解析。

按应用需要选择接口：HTTP 文件转写、本地 MCP 工具、桌面录音或本地字幕流水线。
这些路径的模型、选项和输出字段并不完全相同。直接在进程内推理请使用
[Python SDK](python_api_zh.md)。

[用本地 SenseVoice 在 AutoGPT 里听写消息](#autogpt)。

已经在用 Ollama？[在 Open WebUI 里用语音写消息](#open-webui)。

[在 Linux 上用 Whispering 听写普通话或粤语](#whispering)。

[在 Screenpipe 时间线上查看录音转写](#screenpipe)。

在 Python 里开发语音助手时，可以[直接用 Pipecat 做本地转写](#pipecat)，无需启动 HTTP 服务。 [用 LiveKit Agents 判断何时接话](#livekit-agents)。

[用 LangChain 搜索录音并定位原文](#langchain)

[用 SenseVoice 给 Home Assistant Assist 做本地语音识别](home_assistant_zh.md)，可选 Whisper 应用或 Linux CPU 服务。

[用 VideoCaptioner 给 MP4 添加可开关的字幕轨](#videocaptioner)。

[用 Hermes Agent 转写语音消息](#hermes-agent)，可选[本地插件](#hermes-插件)、命令行或 [GGUF 模型](#gguf-语音消息)。

[用 OpenClaw 在本机 CPU 上实时听写](#openclaw)

## HTTP 服务

**终端 1 · 安装 HTTP 服务。** 在空目录中打开 POSIX shell。PyPI 包自带 `funasr-server`。
如果当前环境已经有能配合使用的 PyTorch 和 torchaudio，直接从 `pip install funasr` 所在行开始。
使用 CUDA 时，请先按[安装指南](installation/installation_zh.md)选择匹配的安装包。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
python -m pip check
```

在 CPU 上启动 SenseVoice。首次运行会下载识别模型和语音活动检测模型。测试客户端期间请保持该终端运行。

```bash
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

**可选的 CUDA 启动方式。** 先在终端 1 停止 CPU 服务，再使用同一端口。

```bash
funasr-server --host 127.0.0.1 --device cuda --model sensevoice --port 8000
```

上传文件使用 `/v1/audio/transcriptions`，运行中服务的 schema 位于 `/openapi.json`，
Swagger UI 位于 `/docs`。这个服务的 `/docs` 不是 FunASR 官网文档目录。
健康检查或模型列表返回成功，不能代替目标模型的真实转写验收。

打包的 `funasr-server` 与[示例 HTTP 服务](../examples/openai_api/README_zh.md#api-contract)
具有不同的默认值、别名和响应结构。启动和请求时都应显式指定 `model`。
转写英语时，先确认 `/v1/models` 列出了 `paraformer-en`，再选择该模型。
SenseVoice 的 HTTP 展示文本已清除富标签，不是专用的情感或事件输出 API。
Nano 与 MLT-Nano 的语种和时间戳能力应按[模型选择指南](model_selection_zh.md)
及实际运行路径区分，不能从 HTTP 接口名称推断。打包服务的自定义模型应通过
`--model-path` 配合正确的 `--hub` 加载，并在请求中指定 `model=custom`；
任意模型 ID 不会自动成为内置 `--model` 别名。

[MOSS-Transcribe-Diarize](moss_transcribe_diarize_zh.md) 是 OpenMOSS 的第三方模型，
有独立部署要求。其原生匿名说话人标签不需要外接 VAD 或说话人模型，不要叠加这些阶段，
也不要假设所有客户端都能呈现其全部输出。

本地服务不会认证下方 SDK 的占位 key。对外提供网络访问前，按
[安全指南](../examples/openai_api/SECURITY_zh.md) 配置 TLS、鉴权、上传大小及速率限制。
CORS 不是身份认证。

## SDK 与 curl

**终端 2 · 验证实际转写。** 在同一目录检查服务，下载一段公开的普通话录音为 `sample.wav`。
下载会覆盖同名文件。最后一条请求把录音发给本机服务。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

```bash
curl -fsSL https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav -o sample.wav && \
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F model=sensevoice \
  -F response_format=verbose_json
```

响应里的 `text` 应与 `欢迎大家来体验达摩院推出的语音识别模型` 接近，标点可能略有差异。
即使启动时已加载 SenseVoice，请求中也要指定 `model=sensevoice`。转写自己的文件时，
将最后一条 curl 命令中的 `@sample.wav` 换成实际文件路径，只执行该请求。

如果使用已有环境，在每个终端激活自己的环境，跳过下文的 `. .venv/bin/activate`。

在终端 2 激活同一个环境，安装 OpenAI 客户端，用刚才的 `sample.wav` 发送相同的 Python 请求。

```bash
. .venv/bin/activate
python -m pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-development")
with open("sample.wav", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="sensevoice",
        file=audio,
        response_format="verbose_json",
    )
print(result.text)
for segment in getattr(result, "segments", []):
    print(segment)
```

使用 SenseVoice 时，`verbose_json` 会请求 VAD 语音区间，不会开启说话人分离、恢复富标签或保证词级对齐。
示例服务把 `sentence_info` 转为分段，没有时返回空列表。打包服务可能生成粗粒度回退分段。
两者均以秒表示分段时间和录音时长 `duration`，无法获取时长时返回 0。示例服务另用 `inference_time` 表示推理耗时。
使用时间戳前请阅读[客户端输出契约](../examples/openai_api/CLIENTS.md#response-formats)。
`json` 和 `text` 是更简单的响应格式。`spk=true` 的说话人处理属于打包 API，
不属于示例服务的请求 schema；另见[说话人标签与身份边界](speaker_emotion_zh.md)。

## 工作流集成

HTTP 节点使用 `POST` 转写端点和 multipart 请求体：二进制文件字段为 `file`，
文本字段为 `model` 与 `response_format`。把音频 URL 写入 `file` 字段不等于上传音频字节。
当 Dify/n8n 运行在容器中时，`localhost` 指该容器而非 FunASR 主机，
应配置经过预期网关、工作流实际可达的服务地址。

- [用 Langflow 转写录音](../examples/openai_api/WORKFLOWS_zh.md#langflow)
- [Dify、n8n 与 webhook worker](../examples/openai_api/WORKFLOWS_zh.md) 提供请求连接示例。
- [JavaScript 和 TypeScript](../examples/openai_api/JAVASCRIPT_zh.md) 提供 SDK 和 multipart 客户端。
- [使用 Vercel AI SDK 获取分段时间戳](../examples/openai_api/JAVASCRIPT_zh.md#vercel-ai-sdk)
- [Postman](../examples/openai_api/POSTMAN_zh.md) 与[冒烟测试](../examples/openai_api/smoke_test.py) 检查已部署端点。
- [Gradio](../examples/openai_api/GRADIO_zh.md) 提供浏览器上传及麦克风示例。
- [OpenAPI](../examples/openai_api/OPENAPI_zh.md) 区分仓库内示例 schema 与已部署打包服务的 schema。

在宿主框架中按这些请求和输出边界注册转写工具。URL worker 示例不是完整的安全下载器；
接受不可信 URL 前，应补充目标白名单、私网阻断、重定向校验、大小限制和超时。
响应字段以上方客户端契约为准，不要假设工作流字段表适用于两种服务实现。
这些示例不代表所有框架版本均已完成
集成验证，也不代表任意不可信下载 URL 都是安全的。

## MCP 服务

**仅运行仓库脚本时需要。** 下文的 MCP、桌面语音输入和字幕示例需要仓库代码。
在包含 `.venv` 的目录下载一次当前示例，记录提交号。如果已有源码，激活环境后直接进入仓库根目录即可。
从仓库根目录运行脚本。

```bash
. .venv/bin/activate
git clone --depth 1 https://github.com/modelscope/FunASR.git FunASR-agent
cd FunASR-agent
git rev-parse HEAD
```

```bash
python examples/mcp_server/funasr_mcp.py
```

执行转写前，应按安装指南准备 PyTorch 和兼容的音频特征后端。
安装工具包或完成 MCP 握手，都不等于模型执行已通过验证；此脚本不需要额外安装 MCP SDK。
MCP 客户端通过 stdio 启动此脚本，它不是 HTTP 监听服务。
配置时使用已准备好的 Python 环境与仓库绝对路径：

```json
{
  "mcpServers": {
    "funasr": {
      "command": "/path/to/.venv/bin/python",
      "args": ["/path/to/FunASR-agent/examples/mcp_server/funasr_mcp.py"],
      "env": {
        "FUNASR_DEVICE": "cpu",
        "FUNASR_MODEL": "iic/SenseVoiceSmall"
      }
    }
  }
}
```

`transcribe_audio` 接受服务端可见、已存在的本地 `audio_path`，也可以是容器中
只读挂载的路径，不接受 URL 或实时流。首次调用可能下载并加载权重。
语种提示为 `auto`、`zh`、`yue`、`en`、`ja`、`ko`；设置 `FUNASR_MODEL` 不会改变
工具 schema，也不能保证另一模型兼容该工具的 VAD 路径。

结果被格式化为 MCP `content` 中的 `type=text`，可包含分段，而不是 HTTP 响应对象。
顶层转写文本会清除富标签；可选的分段文本来自模型输出。
`FUNASR_DEVICE` 默认为 `cpu`，`FUNASR_MODEL` 默认为 `iic/SenseVoiceSmall`。
[MCP 源码与容器说明](../examples/mcp_server/README.md) 提供客户端配置和文件挂载方法。
控制助手及服务端可访问的文件；本地工具本身不是文件系统权限隔离机制。

## AutoGPT

在[自托管的 AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) 聊天框里用语音写消息。前端把录音和草稿末尾最多 800 个字符发给本地 CPU 上的 SenseVoice。先核对输入框里的文字，再发给聊天模型。转写无需 API 密钥，聊天模型单独配置。

**首次安装。** 新建空目录，把 [autogpt.yaml](../examples/openai_api/autogpt.yaml) 和 [funasr-stt.yaml](../examples/openai_api/funasr-stt.yaml) 下载到里面，保留原文件名。在 GitHub 上选择 **Download raw file**。确认本机 3000 端口空闲，在该目录使用 Docker Compose 2.20 或更高版本执行以下命令。首次启动会下载模型并迁移数据库，迁移期间请保持容器运行。

```bash
docker compose -f autogpt.yaml up --build --wait --wait-timeout 1200
docker compose -f autogpt.yaml ps
```

打开 `http://localhost:3000`，登录或注册本地账号。打开聊天页，清空草稿，允许访问麦克风。录一句话，停止后核对输入框里的文字。网页只绑定本机回环地址，转写服务不向宿主机开放端口。执行 `docker compose -f autogpt.yaml stop` 可停止两个服务并保留数据。

**已经从源码部署了多服务版？** 沿用原有的 `autogpt_platform` 目录和项目名。在里面新建 `funasr-local/` 子目录，放入 [autogpt-frontend.yaml](../examples/openai_api/autogpt-frontend.yaml) 和 [funasr-stt.yaml](../examples/openai_api/funasr-stt.yaml)。在 `autogpt_platform` 下执行以下命令。示例使用原有的 `docker-compose.yml`。如果之前还用了其他配置文件，按原顺序放在新文件前面。

```bash
voice() { docker compose -f docker-compose.yml -f funasr-local/autogpt-frontend.yaml "$@"; }
voice up --build --no-deps --wait --wait-timeout 1200 funasr-stt &&
  voice up -d --no-build --no-deps frontend
```

如需恢复，用原配置执行 `docker compose -f docker-compose.yml up -d --no-deps --force-recreate frontend`，再执行 `voice stop funasr-stt`。

**录音失败时。** 使用 localhost 或 HTTPS 访问页面，浏览器才能请求麦克风权限。如果页面提示重新录音，先检查前端的 `TRANSCRIPTION_MODEL=sensevoice` 和 `TRANSCRIPTION_API_BASE_URL=http://funasr-stt:8967/v1`。前端会自动补上 `/audio/transcriptions`。模型名填错也可能被误报为录音不可读。转写容器已包含解码浏览器录音所需的 FFmpeg。默认从 ModelScope 下载模型，也可以在启动前设置环境变量 `FUNASR_HUB=hf` 改用 Hugging Face。

## Hermes Agent

以下两种方式任选一种。经常收语音消息可用[本地插件](#hermes-插件)，偶尔转写可用[命令行](#hermes-cli)。

### Hermes CLI

偶尔收到语音消息时，可以在 Linux CPU 上用 [FunASR 命令行](cli_zh.md) 转写。Hermes 每次收到录音时加载一次 SenseVoice，无需启动语音服务或配置语音 API 密钥。

**先试一条录音。** 在网关所在机器上安装 [FFmpeg](https://ffmpeg.org/download.html)。用运行网关的账号进入 Python 环境，把 `voice note.ogg` 换成一段有人说话的短录音，再运行以下命令。

```bash
python -m pip install torch torchaudio funasr
funasr --device cpu "voice note.ogg"
```

首次运行会下载模型。先确认能看到自己说的话。默认从 ModelScope 下载，若要改用 Hugging Face，在试跑命令和下方配置的 `cpu` 后都加上 `--hub hf`。

**接入 Hermes。** 把以下配置合并到当前使用的 `config.yaml`，移除已有的 `stt.use_gateway: true`。保留 `{input_path}` 原样，[Hermes 会填入录音路径](https://github.com/NousResearch/hermes-agent/blob/v1.1.2/speech/transcription/command.py#L89-L139)，再从标准输出读取转写文字。

```yaml
stt:
  enabled: true
  provider: funasr-cli
  streaming: false
  providers:
    funasr-cli:
      type: command
      command: funasr --device cpu {input_path}
voice:
  streaming_stt: "off"
```

重启网关，发一条语音消息。如果网关找不到 `funasr`，在试跑成功的环境中执行 `command -v funasr`，用返回的绝对路径替换命令开头的 `funasr`。[静音录音可能报输出为空](https://github.com/NousResearch/hermes-agent/issues/132951)。语音消息较多时，可[让 SenseVoice 常驻内存](#hermes-agent-使用本地-sensevoice)。转写在本机完成，Hermes 仍可能把文字发给配置的语言模型。

### Hermes 插件

经常收语音消息或按键听写时，可以让 SenseVoice 常驻内存。录音结束后返回整段文字，无需语音 API 密钥。以下步骤适用于 Linux，需要 Hermes Agent 1.1.2 或更新版本和 FFmpeg。网关与语音服务需在同一网络命名空间。

**启动本地服务。** 请为语音服务单独准备 Python 环境。已有匹配的 PyTorch 和 torchaudio 时可跳过第一行。首次启动可能联网下载模型，请保持服务运行。

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

**安装插件。** 下载[插件 ZIP](https://www.funasr.com/downloads/hermes/a5b0bb24955a/FunASR-Hermes.zip) 和 [SHA-256 校验文件](https://www.funasr.com/downloads/hermes/a5b0bb24955a/FunASR-Hermes.zip.sha256)。压缩包只含[四个源码和说明文件](https://github.com/modelscope/FunASR/tree/13aee7228e1a244141705aabc647920fc8872819/integrations/hermes/funasr-local)。在下载目录执行以下命令。若使用其他配置，请先将 `HERMES_HOME` 指向对应目录。已有安装会原样保留。

```bash
sha256sum -c FunASR-Hermes.zip.sha256 &&
(
  plugins="${HERMES_HOME:-$HOME/.hermes}/plugins"
  mkdir -p "$plugins" || exit 1
  if test -e "$plugins/funasr-local" || test -L "$plugins/funasr-local"; then
    echo "Existing funasr-local installation left unchanged." >&2
    exit 1
  fi
  unzip -n FunASR-Hermes.zip -d "$plugins"
)
```

**选择转写服务。** 将以下字段合并到当前配置的 `config.yaml`，保留其他已启用的插件。请移除旧版命令配置 `stt.providers.funasr` 和 `stt.use_gateway: true`，否则它们可能优先接管转写。

```yaml
plugins:
  enabled:
    - funasr-local
stt:
  enabled: true
  provider: funasr
  streaming: false
  funasr:
    model: sensevoice
    language: auto
voice:
  streaming_stt: "off"
```

重启 Hermes，发一条短语音。粤语可设为 `language: yue`，混合语种建议保留 `auto`。连接失败时先运行 `curl http://127.0.0.1:8000/health`。若要换端口，请同时修改服务端的 `--port`，并运行 `hermes plugins config funasr-local` 设置相同端口。

插件读取所选录音，仅发送给本机监听端口，请使用可信的本机服务。Hermes 仍可能把转写文字发给配置的语言模型。恢复原语音设置后，可运行 `hermes plugins disable funasr-local` 停用插件。

## OpenClaw

**在网页输入框实时听写。** 说普通话时可以看到草稿，停止后保留校正后的文字。
如果要转写收到的录音，直接看[语音消息](#语音消息)，无需安装插件。

[下载 CPU 听写包](https://www.funasr.com/downloads/openclaw/89a2b5853c72/FunASR-OpenClaw.zip)（[SHA-256 校验值](https://www.funasr.com/downloads/openclaw/89a2b5853c72/FunASR-OpenClaw.zip.sha256)）。
包内含 Python 服务端、预编译插件和配置示例。请先安装 OpenClaw。
以下步骤适用于 Linux，Gateway 和识别服务要在同一网络命名空间运行。

**启动识别服务。** 完整解压，进入 `FunASR-OpenClaw` 目录，使用 PyTorch 和
TorchAudio 版本匹配的 Python 环境。首次启动需要下载数 GB 模型。

```sh
sha256sum -c SHA256SUMS
python -m pip install funasr torch torchaudio scipy "websockets>=11"
python start.py
```

保留这个终端，等到出现 `WS server started at ws(s)://127.0.0.1:10095` 再录音。
该服务无需认证，仅监听本机回环地址。已有 FunASR 原生双遍识别服务时，可[单独下载插件](https://www.funasr.com/downloads/openclaw/89a2b5853c72/openclaw-funasr-0.1.0.tgz)。
OpenAI Realtime 和 HTTP 转写接口使用不同的协议。

**安装实验性插件。** 先核对[源码](../integrations/openclaw/README.md#compatibility)和安装包。
安装命令会接受本地插件声明的权限，并可能覆盖同名插件。在同一目录另开终端运行。

```sh
openclaw plugins install ./openclaw-funasr-0.1.0.tgz --force --accept-capabilities
openclaw plugins inspect funasr --runtime --json
```

确认插件状态为 `loaded`，且 `realtimeTranscriptionProviderIds` 包含 `funasr`。
将 `dictation.json` 中的以下两项合并到现有配置，保留其他设置。Gateway 进程已有的同名环境变量优先。

```json
{
  "env": { "vars": { "FUNASR_WS_URL": "ws://127.0.0.1:10095" } },
  "talk": { "transcription": { "provider": "funasr" } }
}
```

运行 `openclaw config validate --json` 并重载 Gateway。
在听写设置中选择 **FunASR Realtime Transcription**，允许浏览器使用麦克风。
试着说“欢迎大家来体验达摩院推出的语音识别模型”，停止后检查输入框中只保留一份终稿。
如果选项显示已就绪却连接失败，检查服务是否已启动，以及 Gateway 的回环地址能否访问服务。
发送消息后，文字可能会交给已配置的语言模型。

**实测范围。** 在 Linux 上用录音模拟 Chrome 麦克风，通过 OpenClaw 2026.12.21
的听写组件和 Gateway 请求处理程序连接本地 CPU 服务，收到多次预览和一份终稿。
测试采用进程内连接，未覆盖账号登录和浏览器到 Gateway 的网络传输。

### 语音消息

在 Gateway 所在机器上转写**收到的语音消息**。使用 OpenClaw [自带的音频处理功能](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/nodes/audio.md)，无需插件或语音服务密钥。[实时通话插件](../integrations/openclaw/README.md#compatibility)仍处于实验阶段。

**先试一段录音。** 在 Gateway 所在的环境中[安装 FunASR](#http-服务) 和 [FFmpeg](https://ffmpeg.org/download.html)。偶尔收语音可以跳过启动服务的步骤。用运行 Gateway 的账号执行以下命令，完成模型下载，检查输出是否只有转写文本。

```bash
funasr "voice note.ogg" -m sensevoice --device cpu -f text
```

把下面的配置合并到当前使用的 OpenClaw 配置文件。保留已有的其他媒体配置，把这项排在其他音频模型之前。如果服务找不到 `funasr`，将 `command` 改为环境中可执行文件的绝对路径。

```json
{
  "tools": {
    "media": {
      "audio": { "enabled": true },
      "models": [
        {
          "type": "cli",
          "command": "funasr",
          "args": ["{{AttachmentPath}}", "-m", "sensevoice", "--device", "cpu", "-f", "text"],
          "timeoutSeconds": 240,
          "capabilities": ["audio"]
        }
      ]
    }
  }
}
```

运行 `openclaw config validate`，重新加载 Gateway，在私聊中发一条短语音，让它复述内容。把 `{{AttachmentPath}}` 保留为一个参数。如果实际调用了别的转写程序，检查 **`tools.media.models`** 和 **`capabilities`**。实测把列表放在 `audio` 下面会触发自动选择。

**经常收语音**时，按上文启动[本机 CPU 服务](#http-服务)，保持服务运行并确保和 Gateway 在同一个网络命名空间。仅用下面的对象替换 `models` 数组里的 `funasr` 项。curl 向本机服务请求纯文本，模型只需加载一次。保留回环地址。

```json
{
  "type": "cli",
  "command": "curl",
  "args": [
    "-q", "-fsS", "--noproxy", "127.0.0.1",
    "-F", "file=@\"{{AttachmentPath}}\"",
    "-F", "model=sensevoice", "-F", "response_format=text",
    "http://127.0.0.1:8000/v1/audio/transcriptions"
  ],
  "timeoutSeconds": 240,
  "capabilities": ["audio"]
}
```

**验证范围。** 两种配置均通过 OpenClaw 2026.12.21 校验。其音频处理模块在 Linux CPU 上转写了普通话 Ogg/Opus 和英语 WAV 文件。测试直接使用本地文件，未连接聊天账号。配置其他候选服务时，失败回退可能向它们发送音频。转写文本也可能传给助手使用的语言模型。

## LangChain

在 CPU 上按关键词查找录音片段。先准备 Python 3.12 和[配套的 PyTorch、torchaudio](installation/installation_zh.md)，在 [FunASR 仓库](https://github.com/modelscope/FunASR)根目录运行英文示例。首次运行从 ModelScope 下载约 940 MB，无需 API 密钥或服务器。

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

CPU 实测，`gold` 命中的语音段为 0.80 到 7.16 秒。加上 `--audio meeting.wav` 并替换关键词即可搜索自己的录音。[复用 LangChain 文档和搜索工具](https://github.com/modelscope/FunASR/blob/main/examples/langchain/README_zh.md)，后续查询无需重复转写。起止时间覆盖整个语音段，不提供单词级定位。

## LiveKit Agents

用户停顿时可能还没说完。在 [LiveKit Agents](https://github.com/livekit/agents) 中，可以用 Jev-Tiny 在 CPU 上判断是否多等一会儿。模型只听音频，可以沿用已有的语音识别服务。

[准备 Tiny 的 CPU 环境和权重](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu)，然后在 **Qwen-Audio-Jev** 仓库根目录运行以下命令。回放无需创建房间、打开麦克风或申请密钥。

```bash
python -m pip install '.[hf]' livekit-agents livekit-plugins-silero
python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny
```

两段录音末尾各补 200 毫秒静音。一次 CPU 实测中，样例 4 的说完概率为 0.124（`wait`，多等一会儿），样例 1 为 0.998（`reply`，可以接话）。加上 `--audio my.wav` 可试自己的录音，要求 16 kHz 单声道 PCM16 WAV，时长不超过 7.8 秒。

[接入 AgentSession](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents) 后，本地语音活动检测（VAD）负责定位停顿。分数低时会话多等一会儿，评分失败或超时则按原有的 VAD 设置处理。

## Pipecat

通过 [Pipecat](https://docs.pipecat.ai/api-reference/server/services/stt/funasr) 在同一个 Python 进程中调用
[SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) 转写整段语音。这个 CPU 示例无需麦克风或 HTTP 服务。
请使用 Python 3.11 或更新版本。首次运行会从 Hugging Face 下载约 944 MB 的模型和英文样例等文件。

```bash
python -m pip install "pipecat-ai[funasr]" torchaudio soundfile huggingface_hub
python -m pip check
```

将以下代码保存为 `transcribe.py`，运行 `python transcribe.py`。

```python
import asyncio
from pathlib import Path

import soundfile as sf
from huggingface_hub import snapshot_download
from pipecat.audio.utils import create_file_resampler
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame
from pipecat.services.funasr.stt import FunASRSTTService


async def main():
    folder = snapshot_download("FunAudioLLM/SenseVoiceSmall")
    with sf.SoundFile(Path(folder) / "example/en.mp3") as clip:
        if clip.channels != 1:
            raise ValueError("Use a mono recording")
        audio = clip.read(dtype="int16")
        rate = clip.samplerate

    pcm = await create_file_resampler().resample(audio.tobytes(), rate, 16000)
    settings = FunASRSTTService.Settings(model=folder, language="en")
    stt = FunASRSTTService(device="cpu", settings=settings)
    async for frame in stt.run_stt(pcm):
        if isinstance(frame, ErrorFrame):
            raise RuntimeError(frame.error)
        if isinstance(frame, TranscriptionFrame):
            print(frame.text)


asyncio.run(main())
```

转写结果末尾应包含 “pieces of gold”。换成自己的短录音时，把
`Path(folder) / "example/en.mp3"` 替换为单声道音频路径，并把 `language` 改成对应语种代码或 `"auto"`。

**音频格式。** 直接调用 `run_stt` 时传入 16 kHz 单声道 PCM16 原始字节。
示例先解码 48 kHz MP3，再重采样一次。接入实时管线时，音频帧采样率应与管线输入采样率一致，
无需指定服务的 `sample_rate`。Pipecat 根据语音活动检测结果切分语句，再将各段重采样后送入模型。

### 说话人停顿时，助手该不该接话？

SenseVoice 在停顿时就可能输出带句号的文字。想看 Pipecat 什么时候把它交给对话模型，可以把 [pipecat_turn.py](../examples/qwen_audio_jev/pipecat_turn.py) 和 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 存到同一个目录，在该目录运行下面的命令。先准备版本匹配的 CPU 版 PyTorch 和 TorchAudio。示例使用 [Jev SDK](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest) 和 [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) 权重（CC BY-NC-SA 4.0，限非商用），无需 API 密钥或大语言模型。

```bash
python -m pip install "pipecat-ai[funasr]" soundfile "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.4/qwen_audio_jev-0.6.4-py3-none-any.whl"
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
python pipecat_turn.py speech-sample.wav --checkpoint ./jev-tiny
```

两次回放末尾都补一秒静音。CPU 实测中，前 4 秒转写到“语音。”时，`stops` 和 `context` 仍为空。播完 5.55 秒，到“语音识别模型。”时，系统把整句话提交了一次。脚本在会话关闭前统计，避免把关闭时清空缓冲区的动作算作接话。换成自己的 16 kHz 单声道 PCM16 普通话 WAV 时，可用 `--cut 3` 改变截断位置。已有 SenseVoiceSmall 的话，加上 `--sensevoice /path/to/SenseVoiceSmall` 可跳过首次下载。

## 桌面语音输入

保持 HTTP 服务运行，在已准备好的仓库内打开另一个终端：

```bash
python -m pip install sounddevice numpy pyperclip openai pynput
python examples/voice_input/funasr_input.py --server http://127.0.0.1:8000/v1 --model sensevoice
```

脚本切换录音状态，将 WAV 上传至 HTTP 服务，再复制转写结果供粘贴。
需要麦克风权限和音频设备支持；macOS 还可能需要辅助功能权限，Linux 自动粘贴使用
`xdotool`，剪贴板及粘贴行为随桌面会话而异。当前 `--lang` 虽然被解析，却没有传入
转写请求，因此在此路径中不是有效的语种控制项。

远程 `--server` 会把录音发送给该端点，不能无条件宣称完全离线、音频不离开本机或
达到固定延迟。部署前请阅读[配置选项](../examples/voice_input/README.md#配置选项)
及[实现](../examples/voice_input/funasr_input.py)。

### Open WebUI

**用语音给 Ollama 写消息。** 保留现有聊天模型和 Ollama 连接。
Open WebUI 将录音交给 FunASR 转写，你可以先修改文字，再发给聊天模型。

1. [启动 SenseVoice CPU 服务](#http-服务)，再[转写示例录音](#sdk-与-curl)。
   要从 **Open WebUI 后端**确认请求能成功。容器部署见下方 Docker 说明。
   后端需要能调用 FFmpeg 和 ffprobe，FunASR 所在机器也要安装 FFmpeg。
2. 在**管理员**的**设置 → 音频 → 语音转文本**中按下表填写并保存。
   选择 OpenAI 只指定接口格式，无需云端密钥。

| 设置 | 两个进程直接运行在同一台机器时的值 |
| --- | --- |
| 语音转文本引擎 | OpenAI |
| 接口地址 | `http://127.0.0.1:8000/v1` |
| API 密钥 | `local`（仅供本地示例占位） |
| 请求格式 | 分片上传（Multipart Upload） |
| 语音转文本模型 | 手动输入 `sensevoice`，即使下拉提示只有 `whisper-1` |

在**个人设置 → 音频**中，如果能选择引擎，请选**默认**。**网页 API** 会绕过 FunASR。
关闭**语音转录文字后即时自动发送**。通过 HTTPS 或 localhost 打开聊天页，
点**语音输入**，允许访问麦克风，说“帮我整理一下会议记录”，再点**确认录制**。
核对输入框里的文字后再发送。Open WebUI 可能在磁盘上保留录音和转写结果。

**Docker 部署。** 桥接网络容器内的 `127.0.0.1` 指向容器自己。
如果两个服务已在同一个私有 Docker 网络中，且 FunASR 以服务名 `funasr`
在该网络监听 8000 端口，接口地址填 `http://funasr:8000/v1`。
若沿用默认容器名 `open-webui`，在宿主机存放 `sample.wav` 的目录运行以下命令。

```bash
docker exec -i open-webui curl -fsS http://funasr:8000/v1/audio/transcriptions \
  -F model=sensevoice -F 'file=@-;filename=sample.wav' < sample.wav
```

确认返回结果包含 `text`。示例服务不校验占位密钥，请勿对外发布 8000 端口。
若宿主机服务仅监听回环地址，单改成 `host.docker.internal` 仍可能连不上。
跨网络请使用[带鉴权的内网网关](../examples/openai_api/SECURITY_zh.md)及其密钥。

**听写失败时先看 FunASR 日志。** 若为 **404**，接口地址应以 `/v1` 结尾，
不要加末尾斜杠。Open WebUI 会自动追加 `/audio/transcriptions`。
若为 **422**，选择分片上传，让请求带上 `file` 字段。

我们用浏览器录制的 WebM/Opus 样音，分别直接上传和先转为 MP3，
通过 [Open WebUI 0.14.3 后端函数](https://github.com/open-webui/open-webui/blob/dd63cdd5ee1124ca10ac73bdea8fae7744dc5be5/backend/open_webui/routers/audio/__init__.py#L914-L977)
调用本机 CPU 上的 SenseVoice。测试范围为 HTTP 请求和模型推理。

### Chatbox 1.25.0

在同一台电脑上启动上文的 SenseVoice HTTP 服务后，可以直接用
[Chatbox 1.25.0](https://github.com/chatboxai/chatbox/releases/tag/v1.25.0)
的麦克风输入，无需运行剪贴板脚本或安装它的依赖。

1. 添加自定义 OpenAI 兼容服务商，将「API 主机」（API Host）设为 `http://127.0.0.1:8000/v1`。若显示「改善网络兼容性」（Improve Network Compatibility），请关闭它，让请求直连本机。若界面要求填写密钥，仅在这个未启用鉴权的本机服务上使用 `local-test` 之类的占位值。
2. 手动添加模型 ID `sensevoice`，类型选「语音识别」（Speech recognition）。在语音输入设置的「语音识别」中选中这个服务商和模型。若列表里找不到它，先检查模型类型。
3. 关闭「用 AI 纠正识别错误」（Correct recognition errors with AI），避免转写文本传给纠错模型。授权麦克风后录一句话，发送前先核对输入框里的文字。发送消息仍会将文本交给所选的聊天模型。

[Chatbox 会自动追加 `/audio/transcriptions`](https://github.com/chatboxai/chatbox/blob/v1.25.0/src/shared/models/transcription.ts)。
如果遇到 404，请检查主机地址是否以 `/v1` 结尾，以及服务端收到的请求是否为 `POST /v1/audio/transcriptions`。

### Whispering

在安装了 [Whispering 7.11.0](https://github.com/EpicenterHQ/epicenter/releases/tag/v7.11.0) 的同一台 Linux 电脑上，
[启动 SenseVoice CPU 服务](#http-服务)并保持运行。
Whispering 内置的 Speaches 选项可直接连接 FunASR，无需另装 Speaches 或填写 API 密钥。

1. 打开 **Settings → Transcription**，将 **Transcription Service** 设为 **Speaches**。
2. 将 **Base URL** 设为 `http://127.0.0.1:8000`，**Model ID** 填 `sensevoice`，**Output Language** 选 **Auto**。
3. 关闭云端文本处理，让转写结果留在本机。允许麦克风访问后，录一句普通话或粤语，停止录音，核对文字后再粘贴。

[Whispering 7.11.0 会自动追加 `/v1/audio/transcriptions`](https://github.com/EpicenterHQ/epicenter/blob/v7.11.0/apps/whispering/src/lib/services/isomorphic/transcription/self-hosted/speaches.ts#L28-L53)。
如果遇到 404，请去掉 **Base URL** 末尾的斜杠或 `/v1`。

### AIRI 接入本地 SenseVoice

在运行 [SenseVoice](https://github.com/QwenAudio/SenseVoice) 的电脑上使用 AIRI 的 **OpenAI Compatible** 转写服务。
使用浏览器时，先停止前面的服务，再按下面的命令重启。把 `http://localhost:5173` 换成可信的 AIRI 页面实际使用的协议、主机和端口，不带路径和末尾斜杠。

```bash
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice \
  --cors-origin http://localhost:5173
```

1. 在 **Settings → Providers → Transcription** 中打开 **OpenAI Compatible**。
2. 在 **Advanced** 中把 **Base URL** 设为 `http://127.0.0.1:8000/v1/`，保留末尾斜杠。
3. 在 **API Key** 中填入 `local-development`。这只是本地服务的占位值，请勿填写云端密钥。
4. 在服务配置的模型栏手动填入 `sensevoice`，在转写测试区允许使用麦克风，录一句话后停止录音，查看转写结果。
5. 打开 **Hearing → Speech recognition**（听觉 → 语音识别），启用听觉并选择同一服务，确认模型仍是 `sensevoice`。

这个版本的 [AIRI 转写入口](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/provider-inference/src/providers/cloud/openai-audio/index.ts)默认返回空模型列表。
如果模型变回 `whisper-1`，请在服务配置里填写模型名，然后重新打开[语音识别页](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/stage-pages/src/pages/settings/modules/hearing/transcriber.vue)。
如果 curl 成功而浏览器失败，核对页面来源是否与 `--cors-origin` 一致。`localhost` 和 `127.0.0.1` 是两个不同的主机名。

如果测试区能显示文字，但听觉里没有结果，请把**置信度阈值**拖到最左侧的**禁用**。
SenseVoice 返回的片段没有 Whisper 置信度分数，[AIRI 的筛选器](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/stage-ui/src/stores/modules/hearing.ts#L100-L121)会把整句话过滤掉。

### Screenpipe

在同一台电脑上启动 [SenseVoice HTTP 服务](#http-服务)。在 Screenpipe 中允许录音并启用音频采集。

1. 在 **Settings → Recording → Transcription engine** 中选择 **OpenAI Compatible**。
2. 将 **API Endpoint** 设为 `http://127.0.0.1:8000`。Screenpipe 会补全请求路径，地址末尾加 `/v1` 会返回 404。**API Key** 留空，模型填 `sensevoice`。
3. 保持 **Send raw WAV audio (instead of MP3)** 未勾选，使用默认的 MP3。点击 [**Test and enable**](https://github.com/screenpipe/screenpipe/blob/25bfae6094f6c44d6f859b341b311b1193eaf610/apps/screenpipe-app-tauri/components/settings/recording-settings.tsx#L2949-L3098)，等待显示 **OpenAI Compatible enabled**。测试只发送一秒静音，返回空文本是正常的。
4. 录一句话，等待后台转写完成。在 [Timeline](https://github.com/screenpipe/screenpipe/blob/25bfae6094f6c44d6f859b341b311b1193eaf610/apps/screenpipe-app-tauri/components/rewind/timeline.tsx#L1557-L1569) 中定位到录音时间，点击顶部导航下方的字幕条，展开 **Audio** 面板查看文字。

### Hermes Agent 使用本地 SenseVoice

在同一台电脑上运行 Hermes Agent 和前面的 CPU 服务。先用上面的 curl 示例确认能返回文字，
再将下面的字段合并到当前 Hermes 配置目录的 `config.yaml` 中，保留 `stt` 和 `voice` 下的其他设置。

```yaml
stt:
  enabled: true
  provider: openai
  streaming: false
  language: ""
  openai:
    base_url: http://127.0.0.1:8000/v1
    api_key: ""
    model: sensevoice
    language: ""
voice:
  streaming_stt: "off"
```

重启客户端后发送一条短语音，查看本地服务是否收到 `POST /v1/audio/transcriptions`。
`openai` 在这里表示[兼容的文件转写接口](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/speech/transcription/cloud.py#L154-L218)。
使用回环地址并留空密钥时，[Hermes 会发送占位值](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/speech/transcription/cloud.py#L480-L493)。请勿在这里填写云端密钥。

如果服务没有收到请求，检查并移除当前配置中旧的 `stt.use_gateway: true`。
它会[优先选择托管网关](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/tools/tool_backend_helpers.py#L275-L290)。
文件转写需要关闭[实时听写](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/apps/docs/content/en/user-guide/features/voice-mode.md#L233-L254)。
语言选项留空时，已设置的环境变量 `HERMES_LOCAL_STT_LANGUAGE` 仍会生效。
这套配置只让语音转写在本机运行。Hermes 仍可能把转写文字发送给配置的语言模型。

#### GGUF 语音消息

偶尔转写短语音时，Hermes Agent 可以在 Linux x64 的 CPU 上直接运行 SenseVoice。
每条语音启动一个进程。频繁转写时可用上方的 HTTP 服务，让模型常驻内存。

1. 将 [Linux x64 压缩包](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6) 中的 `llama-funasr-sensevoice` 放入 `~/bin/`，将 [`sensevoice-small-q8.gguf`](https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF) 放入 `~/models/`。
2. 确认运行 Hermes 的账号能执行该程序和 `ffmpeg`。
3. 将以下[命令行配置](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/speech/transcription/command.py#L89-L137)合并到当前配置目录的 `config.yaml`，移除已有的 `stt.use_gateway: true`，再重启网关。

```yaml
stt:
  enabled: true
  provider: sv-gguf
  streaming: false
  providers:
    sv-gguf:
      type: command
      command: >-
        ffmpeg -nostdin -loglevel error -i {input_path} -vn -ac 1 -ar 16000 {output_dir}/voice.wav &&
        "$HOME/bin/llama-funasr-sensevoice" -m "$HOME/models/sensevoice-small-q8.gguf"
        -a {output_dir}/voice.wav
voice:
  streaming_stt: "off"
```

可以先发一条粤语短语音。对于采用 Opus 编码的 Ogg 或 WebM，FFmpeg 会先解码为临时 WAV 文件。
如果出现 `read audio failed`，检查 `-a` 指向的是否是转换后的 WAV。
Hermes 从标准输出读取转写文字，仍可能将文字发送给配置的语言模型。

## 字幕生成

[用 Buzz 导入视频，导出 SRT 或 VTT](buzz_zh.md)。观看时建议按语音段导出，剪辑定位时可[开启逐词时间](buzz_zh.md#buzz-word-timings)。

仓库自带的字幕脚本直接在本地运行 `AutoModel`。
在已准备好的仓库中，使用本地输入文件及适合的推理环境：

```bash
python examples/subtitle/generate_subtitle.py video.mp4
python examples/subtitle/generate_subtitle.py meeting.wav --spk
python examples/subtitle/generate_subtitle.py podcast.mp3 --format vtt
python examples/subtitle/generate_subtitle.py audio.wav --device cpu
```

默认设备为 CUDA，最后一条命令显式选择 CPU。默认模型为 SenseVoiceSmall，并使用
VAD 和标点模型；这套固定流水线不是任意模型的通用配方。`--spk` 添加 CAM++ 匿名标签，
不验证真实身份。`--format` 选择 SRT/VTT，`--output` 指定输出路径，已有输出文件会被覆盖；
需要保留旧字幕时应指定新路径。`--lang` 将非 auto
语种提示传给推理。`--max-single-segment-time` 的单位是毫秒，当前默认 `60000`。

`--segment-mode readable` 对展示字幕分组，不改写识别文本或标点；`sentence` 保留
原始模型句段分组。两种模式都不修复标点错误，也不保证音素级边界。
应检查实际时间戳是否可用，并对照原音频回放；缺少时间信息时可能回退到零时长 `(0, 0)`
区间，这不是经过验证的字幕。输入解码、模型与依赖加载、GPU 容量
仍需针对环境验证。输出语义见[字幕选项](../examples/subtitle/README.md#options)
及[说话人指南](speaker_emotion_zh.md)。

### VideoCaptioner

在本机[用 CPU 启动 SenseVoice](#http-服务)。另开终端，使用独立的 Python 3.12 环境，确保能运行 [FFmpeg](https://ffmpeg.org/download.html) 和 `ffprobe`。按下方参数运行 [VideoCaptioner 命令行](https://pypi.org/project/videocaptioner/)，音频会发往本机服务。`local` 是占位符，无需云端账号或下载仓库源码。

先选一段**只有一条音轨且没有内嵌字幕**的短视频 `clip.mp4`。两条命令都会覆盖同名输出，请先确认两个输出文件名都未被占用。

```bash
python -m pip install videocaptioner
videocaptioner transcribe clip.mp4 --asr whisper-api \
  --whisper-api-base http://127.0.0.1:8000/v1 --whisper-api-key local \
  --whisper-model sensevoice -o clip.local.srt
```

播放原片，加载 `clip.local.srt`，校对文字和时间轴。SenseVoice 只返回文本时，FunASR 会按音频时长和文本长度估算时间，一条字幕可能跨过停顿。校对后，把 SRT 封装进新视频，无需重新识别。

```bash
videocaptioner synthesize clip.mp4 -s clip.local.srt --subtitle-mode soft -o clip.subtitled.mp4
```

用支持 MP4 字幕的播放器打开 `clip.subtitled.mp4`，在字幕菜单里开关字幕轨。在 Linux 上实测 VideoCaptioner 1.4.2，5.6 秒短片生成了独立的 `mov_text` 字幕轨。双音轨样片转写的是第一条音轨，成片却只保留了标为默认的第二条。
