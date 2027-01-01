# Fun-ASR-Nano 实时 WebSocket 服务 — 快速上手

> 完整文档请参见：[FunASR vLLM 推理引擎指南](../../../../docs/vllm_guide.md)

## 投屏或用 OBS 显示字幕

把 [client_mic.html](../client_mic.html) 保存到本机，用桌面浏览器打开。排练无需模型、录音或联网。

1. 点 **离线试用示例**，再点 **打开字幕窗口**，允许弹窗。**Fun-ASR Captions** 会逐句显示三条预设字幕。第 2.6 秒切换到英文问句，第 5.5 秒显示最后一句中文。再点一次 **离线试用示例** 可重播。已有转写请先下载保存。
2. 把字幕窗口移到投影屏。使用 OBS Studio 时，试用 **窗口采集** 只选这个窗口，裁掉浏览器边框。要叠加到画面上，在主页面勾选 **绿幕**，再在采集端去掉绿色背景。若浏览器打开了新标签，可把标签拖成独立窗口。先私下预览，检查字体和显示范围。
3. 处理真实语音时，按[连接步骤](#先在浏览器试字幕)操作。转写途中打开字幕窗口即可看到最近一句。如果窗口已经打开，开始新会话会自动隐藏文字。确认可以分享后点 **恢复显示**。只展示获准公开的内容。

窗口只保留最新一句，通常最多显示末尾三行。结束后末句仍会保留。点 **隐藏文字** 可立即清屏并继续转写。勾选 **显示临时结果** 可优先显示琥珀色的临时文字。临时结果可能变化，不写入下载文件，每次新会话都会取消勾选。

服务地址、文件名、说话人标签及历史记录保留在主页面。请勿分享主页面。字幕窗口不额外连接服务，取消或出错会清屏。关闭它不会影响转写与下载。需要完整时间轴时，请下载终稿 SRT 或 WebVTT。

## 先在浏览器试字幕

下载 [client_mic.html](../client_mic.html) 到本机，用浏览器打开，点 **离线试用示例**。页面用三句预设文本演示导出，不连接服务，不调用麦克风。选 **SRT**、**WebVTT** 或 **JSON** 下载到本地。切换界面语言不会改变录音的语言提示。

处理自己的录音时，请先确认服务地址和发送权限。

1. 在页面填写已获授权的 WebSocket 地址。需要时可选语言和热词 TXT 文件，每行一个词。实际支持范围取决于服务端模型。
2. 点 **选择音频文件**，选中仓库的[六秒 WAV](../../../../runtime/llama.cpp/tests/sample.wav)，确认后点 **发送文件**。浏览器在本机解码，将所选声道转成 16 kHz 单声道 PCM。点击发送后，音频和所选热词会发往页面上的服务。
3. 等待 **已完成**，再下载 `transcript.srt`、`transcript.vtt` 或 `transcript.json`。说话人开关同时控制页面和 JSON。两种字幕只包含文字和时间。开始新会话或再次试用示例前请先保存。

**双声道通话只听到一方？** 先选文件，再用 **文件声道** 切换。点 **本地试听**，调低音量后点播放器的播放键。点 **保存 WAV** 可将选中的声音另存为 16 kHz 单声道 PCM16 文件。这两步不连接服务器，不打开麦克风，也不会清除上一次的字幕。换文件会重置为声道 1。

| 要听的内容 | 浏览器 | Python 文件模式 |
| --- | --- | --- |
| 单声道或双声道左侧 | 1，默认 | 省略参数或 `--channel 1` |
| 双声道右侧 | 2 | `--channel 2` |
| 双声道两侧的平均值 | 混合左右声道 | `--channel mix` |

混合会把两侧合成一路，不能保留独立声道。仅在两侧都允许上传时发送混音。两个声道相位相反时可能互相抵消，请先试听。声道 2 要求至少两个声道，混合只接受恰好两个声道。不匹配时客户端在连接前报错。麦克风模式不能使用 `--channel`。

仅在有权录音和传输时选择 **开始麦克风转写**。浏览器需要允许访问设备，通常需要安全上下文。点 **结束录音并获取终稿** 后继续等待。如果页面显示超时、断开或取消，本次会话不会提供下载。建立连接、等待各项确认和等待终稿的时限各为 60 秒。先检查服务再决定是否重试。空终稿可下载，SRT 为空文件。

## 启动服务端

```bash
cd examples/industrial_data_pretraining/fun_asr_nano

# 安装依赖
pip install -r requirements.txt
# 按主文档选择并安装与当前 NVIDIA 驱动、CUDA runtime 和 PyTorch wheel 匹配的 vLLM 版本。

# 启动服务
CUDA_VISIBLE_DEVICES=0 python serve_realtime_ws.py --port 10095 --language 中文
```

从 PyPI 安装时无需进入仓库目录；按主文档安装匹配的 vLLM 后，直接运行：

```bash
pip install --upgrade funasr
CUDA_VISIBLE_DEVICES=0 funasr-realtime-server --port 10095 --language 中文
```

### 客户端 VAD / 低延迟对话模式

客户端已经持续执行 VAD 时，可以关闭服务端 VAD 模型，并由客户端明确提交每句话：

```bash
CUDA_VISIBLE_DEVICES=0 python serve_realtime_ws.py \
  --port 10095 --language 中文 --endpoint-mode client
```

PyPI 安装对应的命令为 `funasr-realtime-server --endpoint-mode client`。

同一条 WebSocket 连接上的协议为：

1. 发送文本 `START`；
2. 持续发送 16 kHz、16-bit PCM 二进制帧，服务端仍会返回 partial；
3. 客户端 VAD 检测到句末后发送文本 `COMMIT`；
4. 服务端立即返回一次 `is_final=true`，清理当前句状态但保持连接；
5. 重复步骤 2-4，整个会话结束时发送 `STOP`。

`COMMIT` 不受默认 960 ms final 门槛限制，因此短句也会提交。该模式信任客户端 endpoint，不运行 FSMN-VAD；需要服务端自动去噪和分句时继续使用默认的 `--endpoint-mode server`。

### 渲染 `sentences` 与 `partial`

服务端返回的 `sentences` 是已经由 VAD 或 `COMMIT` 锁定的文本；`partial` 是当前还在说的临时预览，后续消息可能会覆盖它。前端不要只在页面上追加 `sentences`，否则连续讲话时会误以为预览里的尾部文字在最终结果中丢失。推荐每条消息都用“已锁定文本 + 当前预览”重绘显示：

```js
const committed = data.sentences.map((s) => s.text).join("");
const preview = data.partial || "";
render(committed + preview);
```

`partial_start_ms` 表示当前 `partial` 对应的音频起点。启用默认的 `--partial-window-sec 15` 时，长时间不停顿讲话会让预览窗口向前滑动；这只影响临时预览，VAD 锁定句、`COMMIT` 和 `STOP` 的最终结果仍会用完整句段重新解码。

### 热词排查

`HOTWORDS:Tool,客製化,季會` 或 `--hotword-file` 是模型解码阶段的热词偏置，不是确定性文本替换。热词过多、太短、中英文混杂，或音频静音/低音量/长句不停顿时，模型可能把相近声音偏向热词。排查时建议先完全关闭热词跑同一段音频；如果需求是把固定误识别改成正确专名，优先在识别完成后做后处理，而不是把大量词放进模型 hotwords。

实时服务也支持最终文本级后处理，适合“固定错词 -> 正确专名”的确定性纠正，不会参与模型解码，也不会在静音时把声音偏成热词。启动时可以传文件：

```bash
cat > postprocess_hotwords.txt <<'EOF'
哈囉=>客製化
哈罗=>客製化
EOF

funasr-realtime-server --postprocess-hotword-file postprocess_hotwords.txt
```

也可以在同一条 WebSocket 连接中发送：

```text
POSTPROCESS_HOTWORDS:哈囉=>客製化,哈罗=>客製化
```

如果你确实希望模型在解码阶段更偏向某些专名，再使用 `HOTWORDS:` / `--hotword-file`；否则优先使用 `POSTPROCESS_HOTWORDS:` / `--postprocess-hotword-file`。

## 客户端

只想发送文件时，不需要在客户端安装服务端的 PyTorch、vLLM 或模型权重。在仓库根目录打开另一个终端，用 Linux、Python 3.11 和 CPU 即可运行下面的示例。首次安装需要允许下载 Python 包；已经装好依赖、示例录音位于本地且服务可达时，客户端不会主动下载模型。

```bash
python3.11 -m venv .venv-file-client
source .venv-file-client/bin/activate
python -m pip install numpy soundfile librosa websockets
cd examples/industrial_data_pretraining/fun_asr_nano
```

### 先发送文件

在同一终端发送仓库自带的六秒录音。确认服务已经启动，且允许你发送录音和可选的热词。

```bash
python client_python.py --server ws://127.0.0.1:10095 \
    --file ../../../runtime/llama.cpp/tests/sample.wav --response-timeout 60
```

服务收到完整音频和 `STOP` 后，应返回 `is_final: true` 及 `sentences` 列表。没有失败片段时，客户端显示 `Done.` 并以 0 退出。静音可以返回空列表。只看到临时文字、单独的 `stopped` 通知或断线时，还没有拿到完整转写。手动中断文件模式会以非零状态退出。

若 `failed_segments` 非空，终端会显示失败时间段（从 `START` 开始的毫秒数）。`preview only` 表示保留了临时文字，`no transcript` 表示没有文字。两种情况都会以非零状态退出，即使已显示部分句子也不会创建输出文件。先回听原录音的对应区间，确认服务恢复后再重试。

### 保存字幕或结构化终稿

发送前选一个新文件名。默认只发送第一声道。同一段录音只需发送一次。以下命令替代上方的发送命令，适用于已有授权的本机服务。

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file ../../../runtime/llama.cpp/tests/sample.wav --output meeting.srt
```

如果授权的双声道录音 `call.wav` 只需要右侧，改用下方命令。需要两侧时，可将 `2` 换成 `mix` 并另选新文件名。

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file call.wav --channel 2 --output right.srt
```

出现 `Done.` 且退出码为 0 后，把生成的字幕和原音视频一起打开，核对第一句、最后一句和停顿。时间来自服务端的句子区间，单位为毫秒。终端上反复更新的临时文字不会写进文件。[如何检查字幕时间](https://www.funasr.com/blog/generate-subtitles-srt-vtt-from-audio-video.html)

| 需要的结果 | 文件名示例 | 内容 |
| --- | --- | --- |
| 播放器字幕 | `meeting.srt` | 从 1 开始的序号和逗号分隔的毫秒 |
| 网页字幕 | `meeting.vtt` | WebVTT，正文中的标记按普通文字转义 |
| 程序处理 | `meeting.json` | `sentence_info` 列表，每句有 `text`、`start`、`end`，可选整数 `spk` |

两种字幕都把连续空白合为一个空格，不加入说话人编号。SRT 正文将 `-->` 换为 `→`，防止它被误读成时间行。需要保留原文和换行时选 JSON。加 `--no-spk` 可省略 JSON 里的说话人编号。收到空终稿时，SRT 为空文件，VTT 只有文件头，JSON 为 `{"sentence_info":[]}`。

仅在发完音频并请求 `STOP` 后，且 `is_final` 为真、没有失败片段时保存最终回复。服务需提供整数 `duration_ms`，各句的起点不能倒退，终点须晚于起点且不超过总时长。文件名后缀不支持、目标已存在或父目录不存在时，客户端会在连接前退出。请使用支持硬链接的本地目录。写入失败、终稿缺失或时间无效时会以非零状态退出，不覆盖已有文件。先核对错误，避免自动重传录音。输出含转写内容，请妥善保管。

三种格式都能与同一时间原点的单声道 16 kHz PCM16 WAV 一起用于 [Jev 按音质复听](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/ecf455eb1b32b90da8e4c84bcf38b4dba29c7e02/docs/transcript-review.md#中文指南)。使用浏览器时，可将发送前保存的 WAV 与同一声道的字幕配对。也可以先[试听三段公开录音](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/?lang=zh)。在 Jev 仓库根目录用下面的命令检查字幕时间是否落在录音范围内。将两个路径换成实际文件路径。这一步只需要 Python，不会加载模型或上传文件。检查 `ready` 了解有多少段满足 1 到 30 秒的评分长度要求。它无法判断文字正误或区分时长相同的不同录音。

```bash
python examples/review_transcript.py --audio /path/to/meeting.wav \
  --transcript /path/to/meeting.srt --validate-only
```

### 用麦克风录音并拿到最后一句

声音会实时发送给指定的服务。取得录音和传输许可后，确认服务地址可信、系统已有 PortAudio 库，默认设备支持 16 kHz 单声道输入。在上面的客户端环境和示例目录中运行以下命令，`--mic` 和 `--file` 只能选一个。

```bash
python -m pip install sounddevice
python client_python.py --server ws://127.0.0.1:10095 --mic --response-timeout 60
```

需要导出时可在上方命令末尾添加 `--output meeting.json`。麦克风模式只保存转写，不保存录音。

看到 `Recording...` 后说一句话，按一次 **Ctrl+C** 停止录音。客户端会关闭输入设备、发完已采集的音频，再发送一次 `STOP`。请等到 `Done.` 再读取最后的句子。等待最终结果时再次中断可能拿不到末句。如果显示 `0 sentences`，先检查默认输入设备和音量。

文件和麦克风两种模式均用 `START` 和 `STOP` 完成一次会话，不会逐句发送 `COMMIT`。`--response-timeout` 的单位是秒，必须为有限正数，默认 60。它分别限制等待启动确认、可选热词确认和发送 `STOP` 后等待最终回复的时间，不限制录音或上传时长。确认失败时不会发送音频。超时或会话不完整时客户端以非零状态退出，先检查协议和服务端状态，不要自动重复上传录音。

如需浏览器交互，可打开 [浏览器客户端](../client_mic.html)。如有失败片段，浏览器会保留可复制的文字并提示复核区间，收到完整结果后才允许导出。如需脚本测试，可在本示例目录执行 `python client_test.py --server ws://127.0.0.1:10095 --file ../../../runtime/llama.cpp/tests/sample.wav`。

## 远程访问

```bash
ssh -L 10095:localhost:10095 <server>
# 然后本地打开 client_mic.html
```

## 功能

- **vLLM 推理引擎**：支持 tensor parallel 多卡推理；实际速度取决于模型、设备和输入。
- **流式 VAD 分句**：动态静音阈值，自然断句
- **说话人分离 (Beta)**：流式 ID 分配 + 最终重聚类
- **热词定制化**：加载人名、地名等实体词文件
- **语种指定**：Nano 支持中/英/日及中文方言/口音；MLT-Nano 支持 31 种语言
- **幻觉检测**：自动检测重复模式并截断

## 文件列表

| 文件 | 说明 |
|------|------|
| `serve_realtime_ws.py` | 仓库兼容入口，调用 PyPI 包内的 WebSocket 服务端 |
| `client_mic.html` | 浏览器客户端 |
| `client_python.py` | Python CLI 客户端 |
| `client_test.py` | 自动化测试脚本 |
| `热词列表` | 热词文件示例 |
| `demo_vllm.py` | 离线 vLLM 推理 demo |

## 详细文档

- [FunASR vLLM 推理引擎指南](../../../../docs/vllm_guide.md) — 完整文档（离线/流式/WebSocket/API/FAQ）

浏览器回归测试使用本机回环连接、模拟录音回调和固定回复。在已有 Node.js 18+、`playwright`（含 Chromium）及 `ws` 的测试环境中，从仓库根目录运行 `node --test tests/browser_client.cjs`。测试不访问真实麦克风，不运行识别模型。
