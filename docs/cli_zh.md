<span id="command-line-interface"></span>

# 命令行接口

[English](cli.md) | [Python SDK](python_api_zh.md) | [模型选择](model_selection_zh.md)

使用 `funasr` 转写本地音频或视频、保存结构化结果或生成字幕。本指南依据
[`funasr/cli.py`](../funasr/cli.py) 的参数解析器与格式化逻辑；这里的命令不是
HTTP 服务，也不是 Hydra CLI。

<span id="basic-usage"></span>

## 基本用法

用默认的 `sensevoice` 模型转写一个文件，或选择 CLI 支持的模型别名：

```bash
funasr audio.wav
funasr audio.wav --model paraformer
funasr audio.wav --device cpu
```

按任务继续阅读：[结构化 JSON](#json)、[多个文件](#advanced-examples)、
[MP4 转 SRT](#mp4-to-srt)、[SRT 字幕](#srt)、[网页字幕 WebVTT](#vtt)、[双声道通话字幕](#stereo-calls)或[双人访谈说话人字幕](#speakers-and-hotwords)。
输入必须是已存在的本地文件。远程音频需先自行下载；CLI 的位置参数不接受音频 URL。

<span id="mp4-to-srt"></span>

## 给 MP4 视频加字幕

**已有字幕？** [打开本地字幕编辑器](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit&lang=zh)，
拖入 UTF-8 编码的纯文本 SRT 或 WebVTT 文件（最大 1 MB，最多 2,000 条）。
也可以同时拖入原视频，边播放边校对。文件留在本机，无需下载模型或重新转写。

将[九秒普通话示例](https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4)保存为 `chapters.mp4`，也可以把命令里的文件名换成自己的单音轨视频。
在视频所在目录运行下面的命令。已有配套的 PyTorch 和 torchaudio 可跳过第一行。
用 `ffmpeg -version` 确认解码工具可用。已有可用环境时，只需运行最后一行。

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
funasr chapters.mp4 --device cpu -f srt -o ./subs
```

打开 **`subs/chapters.srt`**，或在播放器里将它加载为外挂字幕。示例在 CPU 上生成了三条字幕，
第一条为“这并不是告别，”。可以[打开同一段视频](https://funaudiollm-sensevoice-web.static.hf.space/?demo=video&lang=zh)对照播放。
首次使用会下载 SenseVoiceSmall、FSMN-VAD 和标点模型。换用自己的视频时，请确认音轨与画面起点一致。
多音轨视频请先用 FFmpeg 选择目标音轨，例如 `-map 0:a:1` 选择第二条音轨。

**用 yt-dlp 获取示例（可选）**。在空目录执行下面两行，再运行上面的转写命令。
也可以换成自己有权下载的单文件 MP4 直链。这个格式选择器要求同一文件里同时有音频和视频。

```bash
python -m pip install -U yt-dlp
yt-dlp --ignore-config --no-playlist --no-overwrites -f "best[ext=mp4]" -o "chapters.%(ext)s" "https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4"
```

**给网页播放器用**。已有 SRT 时，用 FFmpeg 转换即可。`-n` 会保留已有的 VTT 文件。

```bash
ffmpeg -n -i subs/chapters.srt subs/chapters.vtt
```

若 `funasr --help` 列出了 `vtt`，也可[直接从视频导出 WebVTT](#vtt)。
在仓库主线版本中，没有系统 FFmpeg 时，可以用 `python -m pip install imageio-ffmpeg` 给 FunASR 提供解码器。
上面的格式转换命令仍需系统能找到 `ffmpeg`。

### yt-dlp

**下载视频时自动配字幕**。[FunASR 插件](https://www.funasr.com/assets/downloads/funasr-yt-dlp.zip)
会在 yt-dlp 把视频移到目标目录后调用本地转写，即使原视频没有字幕轨也能使用。

先确认 `funasr --help` 和 `ffmpeg -version` 能正常运行。在空目录安装 yt-dlp，
把插件单独放进 `plugins` 目录，保留 ZIP，无需解压。请只加载可信的插件。
[查看源码](../integrations/yt-dlp/yt_dlp_plugins/postprocessor/funasr.py)。

```bash
python -m pip install -U yt-dlp
curl -fL --create-dirs -o plugins/funasr-yt-dlp.zip https://www.funasr.com/assets/downloads/funasr-yt-dlp.zip
```

运行下面的命令即可试用。也可以换成你有权下载的视频，保留插件目录，每次换视频时请改用新的文件名。

```bash
yt-dlp --ignore-config --no-playlist --no-overwrites --plugin-dirs plugins --use-postprocessor "FunASR:when=after_move" -f "best[ext=mp4]" -o "lesson.%(ext)s" "https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4"
```

打开 **`lesson.mp4`**，用同目录的 **`lesson.srt`** 播放字幕。
插件默认用 CPU 运行 SenseVoice，首次使用时下载模型。已有的 SRT 会保留，
没有检测到语音时不会创建字幕文件。若有合适的 GPU，可将引号内的选项改为
`"FunASR:when=after_move;model=fun-asr-nano;device=cuda:0"`。

<span id="multilingual-transcription-on-cpu"></span>

## 在 CPU 上转写多语种音频

把一段阿拉伯语短录音保存为 `clip.wav`，在录音所在目录执行下列命令，字幕会写入
**`subs/clip.srt`**。已装好相互兼容的 PyTorch 和 torchaudio 时可跳过第一条命令。
首次运行会下载约 2 GB 的 MLT-Nano 和 FSMN-VAD。使用 PyPI 发布包即可在 CPU 上转写，
无需下载仓库源码或安装 vLLM。

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
funasr clip.wav --device cpu --hub hf --model fun-asr-mlt-nano --language ar -f srt -o ./subs
```

**可选的本地 API**。如果要让多次请求共用一次模型加载，可在同一环境中启动服务。

```bash
python -m pip install fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --hub hf --model fun-asr-mlt-nano
```

在另一个终端进入 `clip.wav` 所在的目录，发送以下请求。服务没有内置鉴权，请只监听本机。

```bash
curl -sS http://127.0.0.1:8000/v1/audio/transcriptions -F file=@clip.wav -F model=fun-asr-mlt-nano -F language=ar -F response_format=verbose_json
```

将两处 `ar` 替换为以下语言代码即可切换语种。

`zh en yue ja ko vi id th ms fil ar hi bg hr cs da nl et fi el hu ga lv lt mt pl pt ro sk sl sv`

西班牙语、法语、德语、意大利语和俄语不在该模型公布的 31 种语言中。
自动识别能转写个别样本，不能据此认定模型支持该语言。

在 FunASR 命令行和随包服务中，省略语言提示或使用 `auto` 即可自动识别。`fil` 也可写作 `tl`。代码不受支持时，
命令行会提示用法，服务端返回 HTTP 400。按上面的命令启动后，`/asr`、`whisper-1`
和省略 `model` 的转写请求均使用多语版。独立示例服务另有自己的模型列表。

标点由 MLT-Nano 生成。字幕和 JSON 分段采用 FSMN-VAD 的语音区间，不提供逐词对齐。
阿拉伯语建议先用清晰的现代标准阿拉伯语短句，再用自己的录音检查简短应答、人名、
数字和环境底噪。参见[阿语样例和适用范围](https://github.com/QwenAudio/Fun-ASR/blob/main/docs/arabic.md)。

<span id="installation"></span>

## 安装与前提

在选定的 Python 环境中安装 FunASR，并按[安装指南](installation/installation_zh.md)
准备前提条件与模型所需的可选依赖。下列是使用命令，不代表全新环境安装验证：

```bash
python -m pip install funasr
funasr --help
funasr --version
```

首次使用可能下载所选模型以及 VAD、标点、说话人组件。需要可用的模型源访问权限
或完整缓存、足够内存，以及对应检查点要求的依赖。默认 `--hub ms` 使用 ModelScope，
`--hub hf` 选择 Hugging Face。PyTorch 报告 CUDA 可用时自动选择 `cuda:0`，否则选择
`cpu`；可用 `--device` 覆盖。这个可用性检查不保证显存充足或模型环境兼容。

<span id="output-formats"></span>

## 输出格式

<span id="text-default"></span>

### 纯文本（默认）

每个输入文件产生一份纯转写文本。模型的 `<|...|>` 富文本标签会被移除，因此它不是
情感或声音事件标签输出接口。

```bash
funasr audio.wav -f text -o ./transcripts
```

未指定 `-o` 时，CLI 将转写结果写到标准输出，模型加载和转写期间的 Python 诊断信息
写到标准错误。`--verbose` 会在标准错误中补充加载与计时信息。用管道处理结果时，
请保持这两个输出流分离。

如果 JSON 或第一条字幕前出现版本或音频后端提示，请使用 `-o` 写文件，
再读取生成的文件。保存多语种字幕时，这样也能避免终端重定向改变文本编码。

<span id="json"></span>

### 结构化结果

```bash
funasr audio.wav --timestamps -f json | jq -r '.text'
funasr audio.wav --timestamps -f json -o ./results
jq '.text' ./results/audio.json
```

以下是**格式化器的示意测试数据**，不是实测识别结果、性能数据，也不保证每个模型都
返回这些可选字段：

```json
{
  "text": "Example.",
  "segments": [
    {"start": 0, "end": 1200, "text": "Example.", "timestamp": [[0, 1200]]}
  ],
  "timestamps": [[0, 1200]],
  "file": "audio.wav",
  "model": "sensevoice",
  "language": "auto",
  "audio_duration_s": 1.2,
  "processing_s": 0.01
}
```

| 字段 | 含义 |
|------|------|
| `text` | 清理标签后的识别文本。 |
| `segments` | 仅当非空 `sentence_info` 生成分段时包含。`start`/`end` 直接复制 SDK 值（句子契约使用毫秒），文本会清理标签。分段内 `timestamp` 可以为 null。 |
| `timestamps` | `--timestamps` 保留的可选顶层模型时间戳。CLI 不将其统一为通用词级结构。示例中的数值对数组使用毫秒；部分模型的字典时间戳表示可能使用秒。 |
| `file` | 输入文件名，不含完整路径。 |
| `model` | 所选 CLI 别名，不是不可变的检查点修订号。 |
| `language` | 用户传入的提示，省略时为 `auto`；不是检测出的语言。 |
| `audio_duration_s` | 音频元数据时长，单位为秒，保留三位小数；`soundfile.info` 无法读取时为 null。 |
| `processing_s` | 每个文件生成调用周围的耗时，单位为秒，保留三位小数。不含初次模型加载和输出格式化、写盘时间，不是端到端延迟。 |

`--timestamps` 只保留模型已经返回的时间戳，**不会请求对齐，也不保证词级时间戳**。
JSON 未指定该参数时省略顶层时间戳，但分段内部的时间戳仍可能存在。纯文本格式不显示
时间戳。模型相关的结果差异见 [SDK 输出契约](python_api_zh.md)。

<span id="advanced-examples"></span>

## 进阶用法

### 一次识别导出多种格式

先用 `funasr --help` 检查是否有 `--also-save`。如果没有，可用 `-f` 分别运行每种格式，
或从仓库的 `main` 分支安装。

运行 `funasr meeting.wav -f json --also-save srt --also-save vtt -o ./results`
可一次生成三个文件。重复指定的格式只写一次。只要包含带时间信息的格式，共用的识别过程
就会启用该模型对应的时间戳、标点和 VAD 配置。可读性分句仅应用于 SRT 和 WebVTT，
JSON 和 TSV 保留原始句子边界。需要在 JSON 顶层保留已有时间戳时，请加上 `--timestamps`。

已有的普通输出文件可能被替换。写入前若检测到转写期间产生的冲突，命令会停止，
已写入的文件不会回滚。

### 多个文件

```bash
funasr first.wav second.wav -f json -o ./results
funasr ./*.wav -f srt -o ./subs
```

模型只实例化一次，多个文件依次处理，每次生成使用 `batch_size=1`。通配符由 shell
展开，这不是并行批推理。输出文件名使用输入文件去掉扩展名后的名称，再加 `.txt`、
`.json`、`.srt`、`.vtt` 或 `.tsv`。输出目录不存在时会创建。请为每个输入使用不同的文件名主干。
例如 `clip.mp4` 和 `clip.webm` 都会生成 `clip.srt`。主线版本会在加载模型前报告本批次的重名冲突。
较早的版本可能直接覆盖，已有的输出文件也可能被后续运行覆盖。

不指定 `-o` 时，多份 JSON 会作为独立的多行对象逐个打印，**不是 JSON 数组或 JSONL**。

CLI 在加载模型前检查所有输入路径。若有路径不存在或指向目录，CLI 会以退出码 1 停止，
本批次不会写出任何结果文件。CLI 没有断点续跑或事务式批处理选项。

<span id="srt"></span>

### 字幕

```bash
funasr audio.wav -f srt -o ./subs
funasr audio.wav -f srt --subtitle-segment-mode sentence -o ./raw-subs
```

SRT 使用 `HH:MM:SS,mmm` 时间格式。SRT、WebVTT 和 TSV 都向 SDK 请求
`sentence_timestamp`、`output_timestamp` 和 `return_time_stamps`。默认的 SenseVoice
字幕路径还会增加 `ct-punc`；结果仍取决于模型是否返回可用的 `sentence_info` 和时间信息。

默认 `readable` 模式会合并符合条件的相邻字幕：间隔不超过 500 毫秒，合并后时长不超过
8 秒，文字不超过 42 个字符，且不跨越已知的说话人变化。长字幕只有在已有时间戳能够
支持文本对齐时才会拆分。这些是分组目标，不能保证每条字幕都满足：无法对齐或不可再拆分
的文本可能超限。CLI 不会编造均匀分布的词级时间戳。`sentence` 模式保留模型原始句子边界。
JSON 和 TSV 不执行这种分组。

使用 `--model fun-asr-nano` 且未启用 `--spk` 或 `--speakers` 时，SRT 和 WebVTT 默认也会检查同一语音段内
至少 1 秒的停顿。只有文字和时间戳对齐，且停顿处适合断句时，才会拆分字幕。
如需保留原始语音段，请使用 `--subtitle-segment-mode sentence`。

没有句子分段时，SRT 回退为单条字幕，先使用可用的时间戳范围，再尝试音频时长。
两者都不可用时，回退字幕可能是零时长；发布字幕前应检查时间信息。

<span id="vtt"></span>

### 网页字幕（WebVTT）

**给网页视频加字幕。** 若 `funasr --help` 中的输出格式包含 `vtt`，直接运行下面的命令。
否则请按 [MP4 转 SRT](#mp4-to-srt) 的步骤生成并转换字幕。

```bash
funasr chapters.mp4 --device cpu -f vtt -o ./subs
```

将网页、视频和 `subs/chapters.vtt` 部署在同一源下。字幕文件采用 UTF-8 编码，
请将响应类型设为 `text/vtt`，并按视频语言修改 `srclang` 和 `label`。

```html
<video controls src="chapters.mp4">
  <track kind="captions" src="subs/chapters.vtt" srclang="zh" label="中文" default>
</video>
```

- 打开字幕文件，检查开头的 `WEBVTT` 和 `00:00:01.250` 这样的时间码。
  静音录音只输出文件头。有识别文本却没有可用时间信息时，命令会报错退出，保留之前的文件。
- WebVTT 沿用 [SRT 的分段规则](#srt)。[双人访谈](#speakers-and-hotwords)
  可加 `--speakers 2` 标注说话人。要标注左右声道，请对[原始双声道录音](#stereo-calls)
  使用 `--split-channels`。
- 单个输入可省略 `-o` 以输出到标准输出，处理多个文件时必须指定 `-o`。
  使用服务端时，参见[通过 HTTP 下载字幕](../examples/openai_api/README_zh.md#http-subtitles)。

<span id="tsv"></span>

### 表格

```bash
funasr audio.wav -f tsv -o ./tables
```

TSV 默认包含 `start`、`end`、`text` 三列，将句子起止时间从毫秒换算成秒，保留三位小数。
没有分段时仅输出一行文本，起止时间均为 `0.000`，不代表推导出的对齐时间。

<span id="stereo-calls"></span>

### 双声道通话字幕

**电话录音里，客户和客服各占一个声道？** [先听样例](https://funaudiollm-sensevoice-web.static.hf.space/?demo=stereo&lang=zh)，
或将[这段 8 kHz 双声道 WAV](https://funaudiollm-sensevoice-web.static.hf.space/example/alternating.wav) 保存为 `call.wav`。
样例把同一个人的三句话依次放在左、右、左声道。网页预览使用预存字幕。
要在本机重新转写，请先查看 `funasr --help`。如果没有 `--split-channels`，
请按[下方说明从源码安装](#speakers-and-hotwords)，再回到录音所在目录运行。

```bash
funasr call.wav --device cpu --split-channels -f srt -o ./subs
```

打开 `subs/call.srt`。用 SenseVoiceSmall 在 CPU 上实测，三句字幕依次为：

```text
[L] 这并不是告别
[R] 这是一个篇章的结束
[L] 也是新篇章的开始
```

- L 和 R 分别表示左右声道。若两个人的声音已经混在同一轨，请改用
  [说话人编号](#speakers-and-hotwords)。分声道转写不能与 `--spk` 或 `--speakers` 同用。
- 选择 SoundFile 可读取的双声道文件。模型只加载一次，按录音的实际采样率分别读取两路音频。
  静音声道不会生成字幕。双方同时说话时，字幕时间可能重叠，请在分享前校对文字和时间。
- `-f text` 输出带标签的文本，`-f tsv` 增加 `channel` 列，`-f json` 用
  `segments[].channel` 标记声道。时间戳保留在各段内，两路可以共用同一段时间。

<span id="speakers-and-hotwords"></span>

### 说话人与热词

**给双人访谈生成说话人字幕**。先将录音保存为 `interview.wav`。如果 `funasr --help`
没有列出 `--speakers`，请在已装好 PyTorch 和 torchaudio 的独立环境中用以下命令
从源码安装。

```bash
git clone --depth 1 https://github.com/modelscope/FunASR.git
cd FunASR
python -m pip install -e .
```

回到录音所在目录运行以下命令。

```bash
funasr interview.wav --device cpu --speakers 2 -f srt -o ./subs
funasr interview.wav --device cpu --speakers auto -f text
```

打开 `subs/interview.srt`，带标签的字幕会以 `[Speaker 0]`、`[Speaker 1]` 等匿名编号开头。
第二条命令自动估计人数，逐段打印文本。首次运行会下载 SenseVoiceSmall、FSMN-VAD 和 CAM++。

我们把[普通话](https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/example/zh.mp3)和[英语](https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/example/en.mp3)
样例用一秒静音隔开，在 CPU 上测试。自动估计将两段都标为 0。使用 `--speakers 2` 后，
先播中文或先播英文，两个片段都会分别标为 0 和 1。这个例子只验证了两段分开发言，发布前请核对字幕。

- 短访谈中两人都被标成同一人时，可传入已知的说话人数（1 至 15）辅助聚类。
  人数填多了，同一人可能被分成多个编号。发言太短或声音重叠时仍可能共用编号。标签缺失或人数不符时，请查看标准错误中的提示。
  编号只在当前文件中有效。
- 使用 `--speakers` 时，语音检测将结束静音阈值设为 350 毫秒，以便区分间隔较短的发言。
  同一个人可能连续出现多行。SenseVoice 按语音活动边界划分发言，省去额外的标点模型。
  JSON 保留原文并在
  `segments[].speaker` 中记录编号。TSV 在 `text` 前增加 `speaker` 列。
  批量处理时，每个文件都使用传入的人数，分别计算编号。
- 需要原有输出格式时，沿用 `--spk`。它会加载 CAM++，将 SDK 返回的 `sentence_info`
  中可用的 `spk` 写入 JSON。纯文本、SRT、WebVTT 和 TSV 仍不显示说话人编号。

需要 JSON 时间戳、热词或其他模型时，可以使用以下命令。

```bash
funasr meeting.wav --model paraformer --spk --timestamps -f json -o ./meetings
funasr audio.wav --model paraformer --language zh --hotwords "FunASR,达摩院"
funasr audio.wav --hub hf --model fun-asr-nano
```

热词使用逗号分隔，去除前后空白并丢弃空项。`paraformer` 别名向 SDK 传入以空格连接的
`hotword` 字符串；其他别名传入 `hotwords` 列表。是否生效取决于模型，而不只是解析器
接受了该参数。只有 `fun-asr-mlt-nano` 会在加载模型前校验 `--language` 代码。

## 使用边界

- 这是本地文件 SDK 包装命令，不是流式推理、网络服务或原生 vLLM 服务。其他路径见
  [部署矩阵](deployment_matrix_zh.md)。
- 下表的五个别名就是 `--model` 的全部选项。不能在这里传任意模型源 ID、本地模型目录
  或后端选择参数。
- `moss-transcribe-diarize` **不是 CLI 模型选项**。请按 [MOSS 指南](moss_transcribe_diarize_zh.md)
  使用独立的 `AutoModel` 适配器或 `funasr-server` 路径，并遵守其依赖与限制；不要将它传给 `--model`。
- 路径检查不验证音频能否解码。推理或依赖异常不会被转成稳定的 JSON 错误对象。
- 速度、内存、语言覆盖、对齐和说话人质量依赖检查点、硬件、环境和音频。本指南不作速度
  或生产容量承诺。

<span id="options"></span>

## 参数参考

`audio` 为一个或多个本地文件路径。下表 `None` 是解析器的真实默认值，不是应在命令行输入的字符串。

| 参数 | 短参数 | 解析器默认值 | 含义 / 可选值 |
|------|--------|--------------|---------------|
| `--model` | `-m` | `sensevoice` | `sensevoice`、`paraformer`、`paraformer-en`、`fun-asr-nano`、`fun-asr-mlt-nano`。 |
| `--hub` | `-H` | `ms` | `ms`（ModelScope）或 `hf`（Hugging Face）。 |
| `--language` | `-l` | `None` | 省略时不向模型传语言参数。`zh`、`en`、`ja`、`ko`、`yue`、`auto` 等显式提示是否支持取决于模型。 |
| `--device` | | `None` | CUDA 可用时自动选择 `cuda:0`，否则 `cpu`；显式设备字符串覆盖自动选择。 |
| `--output-format` | `-f` | `text` | `text`、`json`、`srt`、[`vtt`](#vtt)、`tsv`。 |
| `--subtitle-segment-mode` | | `readable` | `readable` 或 `sentence`，适用于 SRT 和 WebVTT。 |
| `--output-dir` | `-o` | `None` | 将结果写入指定目录。批量导出 WebVTT 或使用 `--also-save` 时必填，省略时写到标准输出。 |
| `--also-save` | | None | 用同一次识别结果额外生成 `text`、`json`、`srt`、`vtt` 或 `tsv`，可重复指定。 |
| `--timestamps` | | `False` | 保留已有顶层时间戳，不请求对齐。 |
| `--spk` | | `False` | 增加说话人模型，JSON 说话人字段取决于 SDK 返回结果。 |
| `--speakers` | | `None` | 已知人数（1 至 15）或 `auto`。启用 `--spk` 并输出说话人标签。 |
| `--split-channels` | | `False` | 左右声道分别转写，按起始时间排列并标注声道。 |
| `--hotwords` | | `None` | 逗号分隔的提示词，按模型别名转发。 |
| `--verbose` | `-v` | `False` | 将 CLI 加载和计时信息写到 stderr。 |
| `--version` | | 不适用 | 打印已安装的 FunASR 包版本并退出，不是模型修订号。 |
| `--help` | `-h` | 不适用 | 打印解析器帮助并退出。 |

<span id="models"></span>

## 模型别名

| CLI 别名 | ASR 模型映射 | 范围 |
|----------|--------------|------|
| `sensevoice` | `iic/SenseVoiceSmall` | 中文、英语、日语、韩语、粤语；CLI 文本移除富文本标签。 |
| `paraformer` | `paraformer-zh` | 中文识别，带 VAD 和标点。 |
| `paraformer-en` | `paraformer-en` | 英语识别，CLI 还会增加标点模型。 |
| `fun-asr-nano` | `FunAudioLLM/Fun-ASR-Nano-2512` | 中文、英语、日语及中文方言/口音；需要额外模型依赖。 |
| `fun-asr-mlt-nano` | `FunAudioLLM/Fun-ASR-MLT-Nano-2512` | 31 种语言，包括阿拉伯语、粤语和韩语。提供语音段时间戳。 |

五种配置均包含 `fsmn-vad`；说话人和标点组件按上文选项逻辑添加。这些映射没有固定模型源
修订号。`fun-asr-nano` 别名不选择独立的 Fun-ASR-MLT-Nano 检查点。
其他检查点请使用 [Python SDK](python_api_zh.md)并参考[模型选择指南](model_selection_zh.md)。

<span id="legacy-cli"></span>

## 旧版 CLI

原有的 Hydra 入口仍为 `funasr-hydra`：

```bash
funasr-hydra ++model=paraformer-zh ++input=audio.wav
```

其 `++key=value` 配置与本指南的 argparse 参数分属两套语法，不要混用。
