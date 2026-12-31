# FunASR OpenAI 兼容 API 低代码工作流配方

[English](WORKFLOWS.md)

只想上传录音、下载文字？[跳到 n8n 转写表单](WORKFLOWS_zh.md#n8n-http-request-节点)，用 CPU 和发布版 FunASR 就能试，无需克隆仓库。

说话人停顿时，应该接话还是继续听？[在 n8n 里用 Jev 比较两段录音](WORKFLOWS_zh.md#n8n-jev)，无需自己启动服务。

[在 Open Notebook 中转写录音](WORKFLOWS_zh.md#open-notebook)，可下载 [Compose 配置](funasr-stt.yaml)为已有笔记本添加 CPU 语音服务。

当你希望让 Dify、Langflow、n8n、HTTP 节点、webhook worker 或其他低代码工作流引擎调用私有 FunASR 语音 API 时，可以从这份配方开始。这些是 multipart HTTP 接入示例，不是对所有工作流产品或版本的兼容保证。

示例服务**没有内置鉴权或上传大小限制**。客户端 URL 中的 `localhost` 不会限制服务端监听地址。本地检查只绑定 loopback；共享前按[安全与网关指南](SECURITY_zh.md)配置 TLS、网关鉴权、上传/时限/速率限制、health/model/schema 私有访问和音频/转写保留策略。占位 API key 不会让服务具备鉴权。

## Dify 语音转文字

在 Dify 应用中使用语音输入，可以安装 [FunASR 官方插件](https://marketplace.dify.ai/plugin/langgenius/funasr)。插件返回转写文本。要读取 `segments` 等 JSON 字段，可用下文的 HTTP 节点。

1. [用 CPU 启动 SenseVoice](../../docs/agent_integration_zh.md#http-服务)，按 [Dify 接入指南](../dify/README_zh.md)先用 [5.5 秒样音](../../web-pages/product-site/assets/audio/speech-sample.wav)核对结果，应看到“欢迎大家来体验达摩院推出的语音识别模型”。
2. 进入**模型供应商 → FunASR**。仅当插件和服务共用网络命名空间时，才把**服务器地址**设为 `http://127.0.0.1:8000/v1`。在 Docker 中使用插件可访问的受保护内网地址。本机测试时 **API Key** 留空。
3. 选择 `sensevoice` 作为语音转文字模型，开启应用的语音输入并试录一段话。验证成功后可跳过下面的示例服务配置。

## AnythingLLM 和 Screenpipe

用 [CPU 版 SenseVoice](../../docs/agent_integration_zh.md#http-服务) 在本机转写录音。装好服务端依赖后，单独开一个终端运行下面的命令。

```bash
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

转写服务均选 **OpenAI Compatible**。两个客户端拼接请求路径的方式不同，地址请按下表填写。

| 客户端 | 填入的服务地址 | 模型 |
| --- | --- | --- |
| AnythingLLM | `http://127.0.0.1:8000/v1` | `sensevoice` |
| Screenpipe | `http://127.0.0.1:8000` | `sensevoice` |

- **AnythingLLM** 在转写设置中填写 **Base URL** 和 **Transcription Model**。模型栏里的 `whisper-small` 是占位提示，请填 `sensevoice`。将[示例录音](../../web-pages/product-site/assets/audio/speech-sample.wav)作为文档上传，检查提取的文本是否包含“欢迎大家来体验达摩院推出的语音识别模型”。这套设置用于音频文档导入，会议助手有单独的处理流程。
- **Screenpipe** 保留默认 MP3，点击 **Test and enable**。这一步只发送一秒静音，结果为空是正常的。征得同意后录一句话，到时间轴的 **Audio** 面板核对文字。客户端会自动补上 `/v1/audio/transcriptions`，地址中请省略 `/v1`。需要 WAV 时再勾选 **Send raw WAV audio (instead of MP3)**。

本机测试时密钥留空。如果导入程序运行在容器里，回环地址指向容器自身，请换成导入程序能访问的[受保护地址](SECURITY_zh.md)。向量化或对话服务仍可能收到转写文本。

遇到 404，检查最终请求路径是否恰好为 `/v1/audio/transcriptions`。遇到模型名错误，打开 `http://127.0.0.1:8000/v1/models`，复制其中的模型 ID。

## Open Notebook

把录音添加到 [Open Notebook](https://github.com/lfnovo/open-notebook) 作为可搜索的资料。SenseVoice 在本机 CPU 上转写，聊天和嵌入模型沿用现有配置。其他模型服务仍可能收到**转写后的文字**。

**已用 Docker Compose 运行 Open Notebook** 时，下载 [funasr-stt.yaml](funasr-stt.yaml)，放在原有 `docker-compose.yml` 旁。在 GitHub 上点击 **Download raw file**。进入该目录，沿用现有的 Compose 项目名，执行以下命令。

```bash
docker compose -f docker-compose.yml -f funasr-stt.yaml up -d --build funasr-stt
docker compose -f docker-compose.yml -f funasr-stt.yaml ps funasr-stt
```

等状态变为 **healthy**。首次启动会下载识别和语音检测模型，保存在可复用的数据卷里。如需从 Hugging Face 下载，启动前设置 `FUNASR_HUB=hf`。此文件要求 Compose 支持 `dockerfile_inline`，并使用项目默认网络。语音服务没有鉴权，不向宿主机发布端口，请只让可信容器加入该网络。

**两个程序都直接在本机运行** 时，按 [HTTP 服务安装步骤](../../docs/agent_integration_zh.md#http-服务) 安装，然后用下面的命令启动。选择 8967 端口，给 SurrealDB 留出 8000 端口。

```bash
funasr-server --host 127.0.0.1 --port 8967 --device cpu --model sensevoice
```

1. 在 **Manage → Models** 添加 **OpenAI Compatible** 配置，命名为 **FunASR**，**API Key** 留空。**Base URL** 在同一 Compose 项目内填 `http://funasr-stt:8967/v1`，两个程序直接在本机运行时填 `http://127.0.0.1:8967/v1`。
2. 在 **Discover Models** 里先选 **STT**，再添加 `sensevoice`。进入 **Default Model Assignments**，把 **Speech-to-Text Model** 设为刚添加的模型。连接测试通过仅代表能读取模型列表。
3. 下载 [5.5 秒普通话样音](../../web-pages/product-site/assets/audio/speech-sample.wav)，在笔记本里作为文件源添加。处理完成后打开该资料，确认能看到“欢迎大家来体验达摩院推出的语音识别模型”，再换成自己的录音。

如果后台进程连不上，请从它所在的网络检查地址。Docker 中的 `127.0.0.1` 指向后台进程所在的容器。地址填写到 `/v1` 即可，客户端会自动加上 `/audio/transcriptions`。

## Langflow

在自己的电脑上用 **FunASR Transcription** 组件转写录音。Langflow 和 FunASR 各用一个 Python 环境，都在同一台主机上运行。

1. 在第一个终端[用 CPU 启动 SenseVoice](../../docs/agent_integration_zh.md#http-服务)，保持服务运行。下载 [5.5 秒普通话样音](../../web-pages/product-site/assets/audio/speech-sample.wav)。在 GitHub 文件页选择 **Download raw file**。
2. 在第二个终端激活一个新的 Python 环境，一起安装 Langflow 和[组件包](https://pypi.org/project/lfx-bundles/)，让安装程序选择兼容的版本。以下 Bash 命令仅用于个人本机测试，允许 Langflow 访问回环地址。

```bash
python -m pip install langflow lfx-bundles
LANGFLOW_SSRF_ALLOWED_HOSTS=127.0.0.1 langflow run --host 127.0.0.1 --port 7860
```

[下载 Langflow 转写流程](../langflow/funasr-langflow.json)，在[本机 Langflow](http://127.0.0.1:7860) 中导入 `funasr-langflow.json`。
如果在 GitHub 打开，请选择 **Download raw file**。不要把网页另存为 JSON。
文件内含三个组件的 Python 代码和 [MIT 许可证](https://github.com/modelscope/FunASR/blob/main/examples/langflow/LICENSE)，导入前可[查看源码](https://github.com/modelscope/FunASR/blob/main/examples/langflow/funasr-langflow.json)。

1. 在 **FunASR Transcription → Audio File** 上传样音。**FunASR Base URL** 保持 `http://127.0.0.1:8000/v1`，**Model** 保持 `sensevoice`，本机服务的 **API Key** 留空。
2. 运行 **Chat Output**，应看到“欢迎大家来体验达摩院推出的语音识别模型”。换成自己的录音即可再次运行。

**Parser** 将 `text` 字段或 `error` 提示交给 **Chat Output**，流程默认关闭聊天消息存储。手动搭建时，将 **Transcript** 连到 **Parser**，模板设为 `{text}{error}`，再连接 **Chat Output**。

- 找不到组件时，在启动 Langflow 的环境中执行 `python -m pip show lfx-bundles`，安装后重启 Langflow。
- 遇到 HTTP 404 时，检查 **FunASR Base URL** 末尾是否有 `/v1`。若 HTTP 400 提示 `Unknown model`，将 **Model** 从 `SenseVoiceSmall` 改为 `sensevoice`。
- FunASR 提供的流程内置了修改过的转写组件。静音时服务若返回 `{"text":""}`，**Chat Output** 会留空。旧流程或从组件面板手动添加的组件可能提示 `missing a text transcript`。请把新版文件导入为新流程，再用样音验证。
- 输出里只有 `error` 时，在运行 Langflow 的环境执行 `curl -fsS http://127.0.0.1:8000/health`，确认返回的 `models_loaded` 包含 `sensevoice`。容器里的回环地址指向容器自身。共享环境请使用受保护的网关，由管理员将指定主机加入现有的 `LANGFLOW_SSRF_ALLOWED_HOSTS`，保留 SSRF 防护。

## 服务预检

先按[示例 README](README_zh.md#快速开始)准备 checkout 和环境。其中固定的源码 revision 不是依赖/模型锁定，也不代表已验证全新安装。以下命令从该 checkout 根目录开始，假定 `.venv` 已准备好。如果服务已经运行，跳过启动直接检查，不要在同一端口启动第二个进程。

```bash
cd examples/openai_api
source ../../.venv/bin/activate
python server.py --host 127.0.0.1 --model sensevoice --device cpu --port 8000
```

准备好 CUDA 依赖后，可将 CPU 命令替换为 `python server.py --host 127.0.0.1 --model sensevoice --device cuda --port 8000`。另一个实现即打包的 `funasr-server` 路线见 [Agent 集成指南](../../docs/agent_integration_zh.md)，其启动默认值、别名和响应字段与本示例不同。

在同一主机的第二个终端进入同一 checkout 的 `examples/openai_api` 目录，激活同一环境。等待模型加载后检查本地服务：

```bash
source ../../.venv/bin/activate
export FUNASR_BASE_URL="http://127.0.0.1:8000"
curl -fsS "$FUNASR_BASE_URL/health"
curl -fsS "$FUNASR_BASE_URL/v1/models"
curl -fsS "$FUNASR_BASE_URL/openapi.json"
```

健康与 schema 检查不验证声学正确性。下方转写命令的 `meeting.wav` 应替换为已有本地音频；README 的公开中文 smoke 样例不是多语言准确率基准。

如果工作流引擎运行在 Docker 中，`localhost` 通常指的是工作流容器自身；主机 loopback 服务不会自动对容器可达。请明确配置私有网关/容器网络，再将 `FUNASR_BASE_URL` 和 worker 的 `FUNASR_URL` 替换为工作流运行时能访问的地址。需要网关鉴权时使用真实凭据；下方本地 curl/Python 示例没有添加鉴权 header。不要为解决连通性而把未鉴权端口直接暴露到公网。

## Postman smoke test

在配置低代码工具前，可以先导入 [Postman collection](POSTMAN_zh.md)，从图形界面跑通 health、模型列表和转写请求；需要按 schema 导入时可使用 [OpenAPI spec](OPENAPI_zh.md)。设置 `FUNASR_BASE_URL`，在 multipart `file` 字段选择本地音频文件，第一次测试建议保持 `MODEL_ALIAS=sensevoice`。

处理离线多人会议时，先按 [MOSS 部署指南](../../docs/moss_transcribe_diarize_zh.md)准备独立的第三方 MOSS 服务，包括 GPU 和文件时长边界。再将 `MODEL_ALIAS` 改为 `moss-transcribe-diarize`，保留 `response_format=verbose_json` 以保留可用的原生匿名说话人 segments。不要添加外部 VAD 或 `spk=true`；录音内标签不是已验证身份，也不是跨录音稳定编号。只修改客户端别名不会完成服务环境准备。

## Multipart HTTP 请求

所有工作流引擎最终都需要发出下面这种请求：

- **Method:** `POST`
- **URL:** `http://<funasr-host>:8000/v1/audio/transcriptions`
- **Body type:** `multipart/form-data`
- **File field:** `file`
- **Text field:** `model=sensevoice`
- **Text field:** `response_format=verbose_json`
- **Timeout:** 根据最长音频时长设置，例如长录音可先设为 300 秒。

等价 curl 命令：

```bash
curl -fsS "$FUNASR_BASE_URL/v1/audio/transcriptions" \
  -F file=@meeting.wav \
  -F model=sensevoice \
  -F response_format=verbose_json
```

把 `text` 映射为转写文本。使用 `model=sensevoice` 时，`response_format=verbose_json` 会请求 VAD 语音区间，不会开启说话人分离。映射其他字段前请查看[客户端响应契约](CLIENTS.md#response-formats)。

- **示例 `server.py`** 将 `sentence_info` 转为 `segments`，缺少该字段时返回 `segments=[]`。`duration` 是录音时长，单位为秒，无法获取时返回 0。若工作流此前用旧版示例的该字段统计推理耗时，请改读 `inference_time`，即 `generate()` 耗时的秒数。`model` 是解析后的请求别名，`language` 回显提交的提示或 `auto`。
- **打包 `funasr-server`：** `duration` 是音频时长秒数，fallback 无法读取音频元数据时可能为 0。它可能返回按文本生成的粗粒度片段，不是强制对齐。verbose 响应有 `task` 和片段 `id`/`words`，但没有顶层 `model`；语言可使用后端检测结果。对非原生说话人模型，`spk=true` 请求独立说话人流程，仍依赖其模型和环境。示例服务没有 `spk` 表单字段。

片段 `start`/`end` 单位为秒，不是 SDK 的毫秒坐标。`speaker` 字段可能缺失、为 null、数字或字符串；标签不标识真实身份。非空片段或 `verbose_json` 都不保证准确字幕对齐。HTTP 展示文本会剥离 SenseVoice 富标签，不等于 SDK 原始标签结果，也不是独立的情绪/事件响应。SDK 字段/选项如 `timestamp`、`timestamps`、`ctc_timestamps`、`use_itn`、hotwords 和原始数组不是额外表单字段；原始 SDK 时间戳不会自动转成 HTTP segments。

以下示例的录音长 3.2 秒，推理耗时 0.42 秒，模型未返回 `sentence_info`。

```json
{"text": "recognized speech", "segments": [], "language": "auto", "duration": 3.2, "inference_time": 0.42, "model": "sensevoice"}
```

以下是 3.2 秒文件对应的打包服务响应示意，含粗粒度 fallback 片段，未开启说话人选项。这些示例说明 schema，不是新模型测量：

```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 3.2,
  "text": "recognized speech",
  "segments": [
    {"id": 0, "start": 0.0, "end": 3.2, "text": "recognized speech", "words": []}
  ]
}
```

## Dify 自定义工具或 HTTP 节点

当 Dify 应用接收上传音频文件，或收到内部音频存储 URL 时，可以使用下面两种模式。

### 直接上传文件

在 HTTP request 节点或自定义工具中配置：

- Method: `POST`
- URL: `http://<funasr-host>:8000/v1/audio/transcriptions`
- Body: `multipart/form-data`
- File part: `file`，绑定到上传音频变量
- Text parts: `model=sensevoice`、`response_format=verbose_json`
- Output variable: 把 `text` 映射为转写文本；使用时间戳或说话人标签前检查 `segments` 是否可用及其来源

### 音频 URL 转写

有些工作流工具只能传文件 URL，而不能直接传 multipart 二进制。multipart `file` 字段中的 URL 字符串不是音频上传。优先直接上传二进制，或传受控存储对象 ID 并由经过审查的存储客户端解析。

下面的 sketch 仅用于运维人员批准的可信存储 URL。目标 allowlist、私网访问策略、重定向校验、下载字节上限与鉴权均**未实现**。`requests.get` 会跟随重定向并将整个响应缓存在内存中；其 timeout 不是字节限制，也不是完整的端到端截止时限。不要把用户提供的 URL 传给这个 helper。接受这些 URL 前，必须使用经过审查的下载边界执行全部控制，包括阻止非预期私网/元数据目标并检查每次重定向。位于可信内网并不能防止 SSRF。

对于这个可信输入示意：

1. 运维人员向 worker 提供已批准的音频 URL 和元数据。
2. worker 从可信存储下载音频。
3. worker 使用 multipart 请求调用 FunASR。
4. worker 返回服务 JSON，由下游检查可选字段。日志不得暴露签名 URL、凭据或私有转写。

在同一已激活的客户端环境安装独立 HTTP 依赖：

```bash
python -m pip install requests
```

按已准备的服务设置 `FUNASR_URL`；默认值用于同主机 worker。工作流可导入以下函数定义，但它们不创建 HTTP 监听器，也不实现入站鉴权/上传限制。

```python
import requests

FUNASR_URL = "http://127.0.0.1:8000/v1/audio/transcriptions"

def transcribe_from_url(audio_url: str) -> dict:
    audio_response = requests.get(audio_url, timeout=120)
    audio_response.raise_for_status()
    files = {"file": ("audio.wav", audio_response.content, "audio/wav")}
    data = {"model": "sensevoice", "response_format": "verbose_json"}
    response = requests.post(FUNASR_URL, files=files, data=data, timeout=300)
    response.raise_for_status()
    return response.json()
```

请把此示意限制在已批准输入内；仅校验主机名不是完整的安全下载策略。

## n8n HTTP Request 节点

**[下载 n8n 音频转写表单](n8n-transcribe.json)** 和 [5.5 秒普通话样音](../../web-pages/product-site/assets/audio/speech-sample.wav)。在 GitHub 文件页请选 **Download raw file**。模板使用四个内置节点，不含凭据，默认停用。

1. **启动服务。** 按[发布版 HTTP 服务](../../docs/agent_integration_zh.md#http-服务)安装并启动 CPU 版 SenseVoice，保持终端运行。已启动上面的 SenseVoice 示例服务也可以直接用。两种方式任选其一。
2. **导入 JSON。** 在私有自托管 n8n 中新建工作流，从文件导入。检查 **Transcribe with FunASR** 的地址。默认的 `127.0.0.1:8000` 要求服务和 n8n 共用网络命名空间。使用 Docker 时改为工作节点能访问的受保护内网地址。
3. **检查设置。** 导入时可能保留实例默认值。在工作流设置中关闭手动、成功和失败执行的数据保存。如果有 **Execution Logic** 选项，选择 **v1**。保存后再核对一次。
4. **测试下载。** 选择 **Execute Workflow**，打开测试表单，上传样音。下载的 UTF-8 文件 `transcript.txt` 应含“欢迎大家来体验达摩院推出的语音识别模型”。要接入其他应用，可直接在 **Transcribe with FunASR** 后读取 `{{$json.text}}`。

表单没有登录验证。仅在私有测试环境使用非敏感音频。发布前请为表单和接口配置访问控制、限制上传大小，并核对[执行记录和数据保留设置](SECURITY_zh.md)。

推荐 HTTP Request 配置：

- **Method:** `POST`
- **URL:** `http://<funasr-host>:8000/v1/audio/transcriptions`
- **Send Body:** enabled
- **Body Content Type:** `Form-Data` / multipart
- **Binary file field:** `file`
- **Additional form fields:** `model=sensevoice`、`response_format=verbose_json`
- **Response Format:** JSON
- **Timeout:** 长录音场景需要调大。

请求之后，使用 `{{$json.text}}` 作为转写文本。先检查 `{{$json.segments}}` 存在且适合任务，再传给后续节点；空片段或粗粒度片段不能作为已验证字幕时刻或说话人分离结果。节点标签和二进制属性配置随所安装的 n8n 版本变化；`file` 是发出的 multipart 字段名，不一定是传入二进制属性的名字。

### n8n OpenAI Audio 节点

对于发送 `model=whisper-1` 的 OpenAI Audio > Transcribe 节点版本，FunASR 会把该兼容别名映射到服务启动时选择的模型，而不是选择 Whisper checkpoint。Base URL 使用可达服务地址并带 `/v1`。非空占位 key 仅适用于未保护的本地端点，访问鉴权网关时应提供真实凭据。请核验所安装节点版本的请求行为，不要假定所有版本相同。此配方用于纯文本转写；需要显式 `response_format` 或服务支持的说话人选项时使用 HTTP Request 节点，仍受上述响应边界限制。

## n8n Jev

[先听 A 和 B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh)。两段录音末尾都补了 512 毫秒静音。你觉得谁说完了？

1. [下载 n8n 工作流](../../web-pages/product-site/assets/workflows/n8n-turn.json)。新建工作流，选择 **Import from File**，导入 JSON 文件。
2. 检查 **Public clips** 和两个 HTTP 请求节点，点击 **Execute workflow**。工作流只把两条公开 WAV 链接发给 [Jev-Tiny 在线演示](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion)，无需密钥或本机模型。
3. 分别打开 **Keep listening** 和 **Reply**。本次实测 A 说完的概率为 0.186，B 为 0.998。阈值设为 0.5 时，仅 B 进入接话分支。两个分支都只展示结果，不会发送消息。

在线演示需要排队，适合对比录音。请勿填入私密音频或带签名的链接。若服务休眠，先打开演示页，待服务启动后重试。结果不完整时，工作流会停止。

[查看工作流源码](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/3d3fedf626698209f5d5ad5f151ef498c5b0ca28/examples/tasks/turn_completion/n8n-turn.json) · [Qwen-Audio-Jev 仓库](https://github.com/QwenAudio/Qwen-Audio-Jev) · [本机实时接话](../../docs/agent_integration_zh.md#livekit-agents)。Tiny 权重采用 CC BY-NC-SA 4.0 许可，限非商业用途。

## Webhook worker 模式

当工作流引擎不能稳定发送 multipart 文件，或音频需要预处理时，可以使用这个函数。此 POSIX 临时文件示例使用同一个 `requests` 依赖，并关闭上传句柄。它接受已在内存中的 bytes，应在缓冲之前限制上传大小；它是函数，不是受保护的 webhook 服务。

```python
from pathlib import Path
import tempfile
import requests

FUNASR_URL = "http://127.0.0.1:8000/v1/audio/transcriptions"

def transcribe_bytes(filename: str, payload: bytes, content_type: str = "audio/wav") -> dict:
    with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".wav") as tmp:
        tmp.write(payload)
        tmp.flush()
        with open(tmp.name, "rb") as audio:
            response = requests.post(
                FUNASR_URL,
                files={"file": (filename, audio, content_type)},
                data={"model": "sensevoice", "response_format": "verbose_json"},
                timeout=300,
            )
    response.raise_for_status()
    return response.json()
```

这里未实现音频转码、文件大小检查、请求 ID、入站/上游鉴权和重试策略。共享前在相应边界执行这些控制；重试可能重复执行昂贵的转写工作。

## 生产环境护栏

- 在跨团队共享 FunASR 服务前，先加好鉴权、TLS、上传大小限制和限流；代理和网关模式见 [安全与网关指南](SECURITY_zh.md)。
- 使用 `/health` 做工作流 readiness check，使用 `/v1/models` 校验模型别名。
- 记录 request id、音频时长、模型别名、响应格式、设备、延迟和错误类型。
- 按最长音频时长设置工作流超时；超长录音建议先切分，再交给低代码工具处理。
- 私有音频放在可信存储中，避免把签名 URL、凭据或转写文本写入公开日志。
- 上生产前，至少用一个公开 smoke 样例和一个真实业务样例完整跑通同一条工作流。

## 故障排查

- **工作流能访问 `/health`，但转写失败:** 确认请求是 `multipart/form-data`，且二进制字段名是 `file`。
- **Dify 或 n8n 访问 `localhost` 失败:** 换成工作流运行时可访问的主机名、Compose service name 或 Kubernetes service name。
- **响应中没有可用 `segments`:** 选择 `response_format=verbose_json` 并确认已部署的模型。静音或缺少 `sentence_info` 时可能返回空列表。说话人标签取决于模型和配置。
- **请求超时:** 调大 HTTP timeout，或先切分长录音。
- **第一次请求很慢:** 使用 `--model sensevoice` 预加载模型，并用 `/health` 做 readiness check。
- **模型别名未知:** 调用 `/v1/models`，使用返回列表中的别名。
