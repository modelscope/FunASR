[English](./community_projects.md) | [简体中文](./community_projects_zh.md)

# FunASR 社区集成

可以[用 Xinference 导出 Nano 字幕](#xinference)、[用 WhisperLiveKit 生成 SRT 和实时字幕](#whisperlivekit)、[用 AutoClip 校对视频字幕](#autoclip)、将[录音转为 Markdown](#markitdown)、[用 Luna Translator 试译一段录音](#luna-translator)、[在 textgen 中听写](#textgen)、[接入 RAGFlow](#ragflow)、[在 OpenMAIC 课堂中使用语音](#openmaic)、使用 [SpeechRecognition 插件](#speechrecognition)、[用 Voxtype 转写 WAV](#voxtype)，也可以查看[已在上游集成的项目](#speech-to-speech)。上游条目均已对照项目默认分支核验，有合并记录时附上对应链接。各项目自行决定发布节奏、硬件支持和 API 兼容性。

## MarkItDown

**把录音转成带时间标记的 Markdown。** 在新建的 Python 3.10 或更高版本虚拟环境中安装 [FunASR 为 Microsoft MarkItDown 提供的插件](https://github.com/modelscope/FunASR/tree/main/examples/markitdown)。将 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 保存到当前目录。

```bash
python -m pip install https://www.funasr.com/assets/downloads/markitdown-funasr.zip
markitdown --list-plugins
markitdown --use-plugins speech-sample.wav -o notes.md
```

确认插件列表里有 `funasr`，再执行最后一条命令。打开 `notes.md` 即可查看转写，**00:00** 表示样音第一段话的起点。换成自己的 WAV、MP3、M4A、MP4 或 FLAC 文件即可处理 30 分钟以内的录音。SenseVoice 在 CPU 上自动识别普通话、粤语、英语、日语和韩语。

首次运行时会下载本地尚未缓存的 SenseVoiceSmall 和 FSMN-VAD。离线使用时，分别将 `FUNASR_MARKITDOWN_MODEL` 和 `FUNASR_MARKITDOWN_VAD` 设为两个模型的本地目录。命令行会启用环境中所有已安装的插件。处理私密录音时，请使用[禁用内置转换器的 Python 示例](https://github.com/modelscope/FunASR/tree/main/examples/markitdown#local-files-only)。

## Luna Translator

**先听一段普通话，再看英文字幕。** 用 [Luna Translator 社区版 v0.4.0](https://github.com/VUILabsAI/Luna-Translator/releases/tag/v0.4.0) 源码和[这段 5.5 秒的录音](../web-pages/product-site/assets/audio/speech-sample.wav)试用本地同传。SenseVoice 在 CPU 上把语音转成中文，另一个本地模型负责翻译。只看字幕可以跳过语音合成，全程无需云端密钥。

**1. 启动识别服务。** 在新建的 Python 虚拟环境中运行以下命令。首次运行会下载 SenseVoiceSmall 和 FSMN-VAD，请保持这个终端运行。

```bash
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

**2. 接上翻译模型。** 在同一台机器上启动支持流式输出（SSE）的对话服务。下例假设 Ollama 已加载 `qwen2.5:3b`。使用其他本地服务时，修改 `LOCAL_LLM_URL` 和 `LOCAL_LLM_MODEL`。安装 Go 和 Node.js 后，在 Luna 源码根目录另开终端，启动中继服务。只允许可信设备访问 8080 端口。

```bash
export DEMO_MODE=false DATA_DIR="$HOME/.luna-local"
export LOCAL_STT_URL=http://127.0.0.1:8000/v1/audio/transcriptions
export LOCAL_STT_MODEL=sensevoice
export LOCAL_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
export LOCAL_LLM_MODEL=qwen2.5:3b
go -C backend run .
```

**3. 试译录音。** 在 Luna 源码根目录再开一个终端。

```bash
npm ci
npm run dev --workspace web -- --host 127.0.0.1
```

打开 `http://127.0.0.1:5173`，用 `$HOME/.luna-local/admin-password` 中的密码登录。确认页面提示由本机或局域网模型处理，选择中文译为英语。用文件测试时，可以拒绝浏览器的麦克风请求。在“音频输入”下点击“选择 WAV 测试音频”，选中下载好的录音，点击“快速开始”，阅读授权提示后继续。

原文应以“欢迎大家来体验”开头，随后出现英文字幕。请对照原声核对专名，试跑中“达摩院”就曾被识别为“打摩院”。如有原文却没有译文，请检查翻译服务的模型名和流式输出。长句会在停顿或达到分段时长上限时提交，详见 [Luna 本地同传设置](https://github.com/VUILabsAI/Luna-Translator/blob/v0.4.0/docs/providers.md)。

**4. 保存双语字幕。** 等待录音自动结束并显示译文。点“返回”，再点“更多设置” → “查看历史记录”，打开刚才的“同传记录”。“字幕内容”默认只导出译文。改选“双语（原文在上）”，再点击“下载 .srt 字幕”或“下载 .vtt 字幕”。打开文件，检查同一个时间段内中文在上、英文在下。

## textgen

**给聊天草稿补一段口述。** [FunASR STT 扩展](https://github.com/zhifu-gao/funasr_stt) 在运行 [textgen](https://github.com/oobabooga/textgen#installation) 的机器上用 SenseVoiceSmall 转写。请先安装完整版 textgen、Git 和 FFmpeg。停止服务，进入 textgen 的 Python 环境，在 `server.py` 所在目录执行以下命令。先关闭其他麦克风扩展。

```bash
git clone https://github.com/zhifu-gao/funasr_stt.git extensions/funasr_stt
python -m pip install -r extensions/funasr_stt/requirements.txt
python server.py --extensions funasr_stt
```

打开 **FunASR STT → Settings**，取消勾选 **Send automatically when the chat box is empty**，这样空白输入框里的听写结果也会等你确认。先打一行字，再点 **Rec.**，允许浏览器使用麦克风，说完点 **Stop**。第一次需要下载模型，可能会慢一点。转写结果应另起一行，前面的草稿仍在。核对后再发送。

如果找不到 **Rec.**，先看 **Session → Available extensions** 里有没有 `funasr_stt`。如果没有，检查启动目录下是否有 `extensions/funasr_stt/script.py`，然后重启 textgen。

## RAGFlow

**用本地模型转写 RAGFlow 中的音频文件。** 如果 RAGFlow 与语音服务运行在同一台主机上，可在新的 Python 环境中启动 CPU 服务。首次运行会下载 SenseVoiceSmall 和 FSMN-VAD。

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

把[示例音频 speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 保存到当前目录。另开一个终端运行以下命令，确认返回的 `text` 字段包含转写文字。

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions -F model=sensevoice -F file=@speech-sample.wav
```

1. 在 RAGFlow 中选择 **FunASR** 服务商，基础地址填写 `http://127.0.0.1:8000/v1`。[服务商适配器](https://github.com/infiniflow/ragflow/blob/v1.1.0/internal/entity/models/funasr.go) 会自动拼接转写路径。
2. 类型选 **ASR**，模型 ID 填 `sensevoice`。在 v1.1.0 中，如果已添加的模型被归为 **Chat**，把鼠标停在模型类型标签上，点铅笔图标。取消 **Chat**，只勾 **ASR** 并保存。包含 [RAGFlow #24464](https://github.com/infiniflow/ragflow/pull/24464) 的后续版本已修复刷新时的类型误判。
3. 如果[模型目录](https://github.com/infiniflow/ragflow/blob/v1.1.0/conf/models/funasr.json) 发送的 `SenseVoiceSmall` 被服务端拒绝并返回 HTTP 400，请点模型列表旁的 **…**，添加自定义模型 `sensevoice`，类型选 **ASR**。已添加的模型名称无法直接修改。先用同一段 WAV 试转写，再批量导入。

**导入手机录音。** 包含 [RAGFlow #24521](https://github.com/infiniflow/ragflow/pull/24521) 的版本可以直接将 M4A 录音导入数据集。如果当前版本跳过 M4A 文件，可用 FFmpeg 在本地转为单声道 WAV 后上传。命令保留原录音，遇到同名输出文件时会停止。

```bash
ffmpeg -n -i "Voice Memo.m4a" -vn -ac 1 -ar 16000 -c:a pcm_s16le "Voice Memo.wav"
```

先将 `speech-sample.wav` 上传到测试数据集并执行解析。在解析后的文本中查找「语音识别」。如果语音服务已返回文字，数据集却没有内容，请检查执行任务的容器能否访问语音服务，以及数据集选用的语音识别模型。

**Docker 部署时**，容器内的 `127.0.0.1` 指向容器自身。请填写 RAGFlow 执行任务的容器能访问的地址。例如，名为 `funasr` 的服务在同一私有网络内监听时，可使用 `http://funasr:8000/v1`。服务默认没有鉴权，请勿将端口暴露在公网。

## OpenMAIC

**在[自部署的 OpenMAIC 课堂](https://github.com/THU-MAIC/OpenMAIC/releases/latest)中用麦克风提问。** 在运行 OpenMAIC 的同一台电脑上启动 SenseVoiceSmall。语音识别无需 API 密钥，课堂使用的语言模型需另行配置。

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

OpenMAIC 在启动目录读取 [openmaic.yml](https://github.com/THU-MAIC/OpenMAIC/blob/v1.8.1/packages/docs/content/docs/configuration.mdx)。只设置 `ASR_FUNASR_BASE_URL` 无法启用语音输入。

[下载语音配置示例](../examples/openai_api/openmaic.yml)。已有同名文件时，只合并下方两个条目，保留课堂模型等现有配置。

```yaml
providers:
  localasr:
    preset: funasr-asr
    baseUrl: http://127.0.0.1:8000/v1
slots:
  asr: localasr:sensevoice
```

重启 OpenMAIC，通过 localhost 或 HTTPS 打开课堂，允许浏览器使用麦克风。

1. 打开「设置 → 模型与服务 → 分项配置」，在「语音」这一行点右侧的当前选项或「配置」。这一行可能显示的是朗读用的音色。
2. 切换到「语音识别」，点击「管理服务商」。在「已添加」中找到 `localasr`，点旁边的「编辑」。
3. 在「试一试识别」下点「开始录音」，说一句「明天上午九点上课」，再点「停止录音」。看看文本框里是否出现了刚说的话。

如果「语音」旁有锁图标，请联系工作区管理员检查配置。如果找不到 `localasr`，检查启动 OpenMAIC 的目录里有没有 `openmaic.yml`，修改后记得重启。

旧版界面请打开「设置 → 模型服务 → 语音识别」，选中「FunASR（本地）· localasr」，在「测试 ASR」下录音。

请在服务端配置本机地址。工作区的提供商表单会拒绝回环地址。如果 OpenMAIC 在单独的容器里运行，请将 `127.0.0.1` 换成该容器能访问的私网服务地址。

## SpeechRecognition

**在 CPU 上转写 WAV 文件。** [FunASR 维护的独立插件](https://github.com/modelscope/FunASR/tree/main/examples/speech_recognition) 使用 SpeechRecognition 的实验性插件接口，需要单独安装。请用 Python 3.10 或更高版本新建虚拟环境。

```bash
python -m pip install https://www.funasr.com/assets/downloads/funasr-speechrecognition.zip
```

把 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 保存到当前目录。程序启动时调用一次 `load_recognizer_plugins()`，它会加载当前环境中所有已安装的 SpeechRecognition 插件，请确认这些插件都可信。

```python
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

load_recognizer_plugins()
r = sr.Recognizer()
with sr.AudioFile("speech-sample.wav") as source:
    audio = r.record(source)
print(r.recognize_funasr(audio, language="auto"))
```

默认在 CPU 上运行，首次使用时从 ModelScope 下载未缓存的 `iic/SenseVoiceSmall`。已有模型时，给 `recognize_funasr()` 加上 `model="/path/to/SenseVoiceSmall"`，指向本地权重目录。换用自己的 WAV 文件时，修改 `sr.AudioFile()` 中的路径。

<a id="speech-to-speech"></a>
## Hugging Face speech-to-speech：SenseVoice
[PyPI 正式版](https://pypi.org/project/speech-to-speech/) 已包含 [SenseVoiceSmall 原生后端](https://github.com/huggingface/speech-to-speech/pull/319)。
在 Python 3.11 或更新版本的独立环境中安装。安装选项是 `sensevoice`，启动时用 `sense-voice`。

```bash
python -m pip install "speech-to-speech[sensevoice]"
speech-to-speech serve --stt sense-voice \
  --sense_voice_stt_device cpu \
  --sense_voice_stt_model_name FunAudioLLM/SenseVoiceSmall \
  --sense_voice_stt_language zh --help
```

`--help` 只检查参数。先用一段录音测试 CPU 转写，无需启动 LLM 或 TTS。
下载[单文件示例](https://github.com/modelscope/FunASR/blob/main/examples/speech_to_speech/transcribe.py)（选择 **Download raw file**）和[普通话样音](../web-pages/product-site/assets/audio/speech-sample.wav)，保存到同一目录后运行。

```bash
python transcribe.py speech-sample.wav --language zh
```

终端应显示“欢迎大家来体验达摩院推出的语音识别模型。”。首次运行会下载模型。
已有完整模型目录时，可在命令末尾加 `--model /path/to/SenseVoiceSmall`。
其他录音请用 16 kHz 单声道 PCM16 WAV。语言可选 `auto`、`zh`、`yue`、`en`、`ja`、`ko`。

按照[上游说明](https://github.com/huggingface/speech-to-speech)配置其余语音服务后，去掉 `--help` 即可启动。
设备选项只控制语音识别。LLM 和 TTS 可能单独联网或需要密钥。
接入真实音频前检查 `--log_transcripts` 和上游日志设置。
上面的单文件示例会打印识别结果。分段识别可产生多次中间结果，最终文本以完成事件为准。

## Xinference

**把录音变成带时间码的字幕。** 已在本机启动 Xinference 服务的读者，可以用 Nano 的实时接口做一次练习。发送录音时，模型可能把“开放时间”暂时听成“开饭时间”。脚本等整段录音结束后才把确认的句子写入 SRT，避免把预览里的错字和重复句带进字幕。

**启动模型。** 已启用实时转写的实例可以跳过这一步。以下命令使用已有的 PyTorch 工作环境，请先确认该环境能加载 Fun-ASR-Nano，并能导入 `funasr.models.fsmn_vad_streaming.dynamic_vad` 中的 `DynamicStreamingVAD`。首次运行可能需要下载模型。

```bash
xinference launch --model-type audio --model-name Fun-ASR-Nano-2512 --model-uid nano --disable-virtual-env --realtime true
```

**导出字幕。** 把 [xinference_srt.py](../web-pages/product-site/assets/workflows/xinference_srt.py) 和 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 下载到同一个空目录。打开终端，进入该目录，使用 Python 3.11 或更新版本。把 `nano` 换成运行中实例的 UID。重定向会覆盖同名文件。

```bash
python -m pip install "websockets>=15"
python xinference_srt.py speech-sample.wav --model-uid nano > speech.srt
```

打开 `speech.srt`，检查序号、起止时间和文字。下面是 MLT-Nano 在这段录音上的一次实际输出。不同模型的断句、标点和时间可能略有差别。

```text
1
00:00:00,610 --> 00:00:05,546
欢迎大家来体验达摩院推出的语音识别模型。
```

- **选择模型。** 在 [Xinference v5.2.0](https://github.com/xorbitsai/inference/releases/tag/v5.2.0) 上使用上面的 Nano 命令。要实时使用多语种模型，请使用包含 [#7035](https://github.com/xorbitsai/inference/pull/7035) 的版本，将模型名替换为 `Fun-ASR-MLT-Nano-2512`，并在两条命令中使用同一个新 UID，例如 `mlt`。
- **换成自己的音频。** 使用 16 kHz 单声道 PCM16 WAV。静音可以成功生成空文件。如果命令报错，先检查服务地址、实例 UID 和 `--realtime true`。脚本默认访问 `http://127.0.0.1:9997`。连接远端服务时，用 `--endpoint` 指定可信的 HTTPS 地址。需要认证时，通过环境变量 `XINFERENCE_API_KEY` 提供密钥。

## WhisperLiveKit

**用 SenseVoiceSmall 从录音生成 SRT。** 下载[示例录音](../web-pages/product-site/assets/audio/speech-sample.wav)，保存为 `speech-sample.wav`，在文件所在目录打开终端。无需麦克风或启动服务。

新建并激活 Python 3.11–3.13 环境，确保终端能运行 FFmpeg。[WhisperLiveKit 0.2.30](https://pypi.org/project/whisperlivekit/0.2.30/) 的 `funasr` 可选依赖会安装 FunASR 1.4 系列。以下示例在 Linux CPU 上验证。Linux 或 Windows 可先安装配套的 CPU 版 PyTorch 和 TorchAudio。macOS 请跳过这个 CPU 专用源。

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

安装 WhisperLiveKit 并转写录音。首次运行会下载模型。

```bash
python -m pip install "whisperlivekit[funasr]>=0.2.30"
wlk transcribe --backend funasr --language auto --format srt speech-sample.wav -o sample.srt
```

打开 `sample.srt`，应能看到时间码和“语音识别模型”。发布前请核对专有名词。换用自己的录音时，把 `speech-sample.wav` 替换为文件路径，另选输出文件名。

**用麦克风看实时字幕（可选）。** 在同一环境运行以下命令。

```bash
wlk --backend funasr --language auto --host 127.0.0.1
```

打开 `http://127.0.0.1:8000`，点击录音按钮并允许使用麦克风。说一句话，停顿片刻，查看字幕。按 Ctrl+C 停止服务。[SenseVoice 后端](https://github.com/QuentinFuxa/WhisperLiveKit/pull/385) 可自动识别普通话、粤语、英语、日语和韩语。在 0.2.30 中，部分英语录音可能导致实时连接断开（1011）。遇到这种情况，可先保存录音，再用上方文件命令转写。

## AutoClip

**先在浏览器里试改字幕。** 这段 [9 秒样片](https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4) 的[两条字幕](../web-pages/product-site/assets/workflows/chapters.srt)已由 [AutoClip 的本机 SenseVoice 转写功能](https://github.com/zhouxiaoka/autoclip/pull/244)生成。校对时无需安装 AutoClip 或下载模型。

1. 保存样片和 `chapters.srt`。进入 [SenseVoice 网页编辑器](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit&lang=zh)，点「打开字幕」选取 SRT，再点「添加音视频」载入 MP4。两个文件都留在浏览器里。
2. 回听从第 3.16 秒开始的第二条字幕。点「修改文字」，在“结束，”后按回车换行，时间保持不变。点「应用修改」，再点「下载 SRT」。

**给自己的视频生成字幕。** 以下界面以 [AutoClip 桌面版 v1.8.4](https://github.com/zhouxiaoka/autoclip/releases/tag/v1.8.4) 为例。

1. 先配置精彩片段分析。若要让字幕留在本机，可选择 Ollama 或 LM Studio 中已启动的本地模型。云端分析服务会接收字幕文本。
2. 在「设置 → 服务商与模型」搜索 `SenseVoice`。若出现「使用 SenseVoice」，先选中它，再点「准备模型」。首次准备需要联网，建议预留至少 8 GB 磁盘空间。显示「模型已就绪」后保存设置，确认「语音转字幕」选中「本机 SenseVoice」。
3. 把一段有人声的视频拖到首页，跳过添加字幕，让 AutoClip 识别音轨。内置示例自带字幕，会跳过识别。选择平台后点「生成成片」。
4. 在成片卡片里点「下载」旁的下拉箭头，选「下载字幕 (.srt)」。这里导出的字幕跟随剪辑后的成片时间轴，前面的两条示例字幕对应原片时间轴。

## bili2text

**在 CPU 上转写本地视频。** 从 [bili2text v0.4.2](https://github.com/lanbinleo/bili2text/releases/tag/v0.4.2) 下载 `.whl` 到空目录，在该目录打开 Linux Bash，确保能运行 uv、curl 和 FFmpeg。使用新版时替换安装包文件名即可。[同一个 ONNX 仓库](https://modelscope.cn/models/iic/SenseVoiceSmall-onnx) 已提供全部四个文件，包含分词器。

```bash
uv venv --python 3.12
. .venv/bin/activate
uv pip install --torch-backend cpu "./bili2text-0.4.2-py3-none-any.whl[sensevoice]"
mkdir -p sensevoice
for f in model_quant.onnx am.mvn config.yaml chn_jpn_yue_eng_ko_spectok.bpe.model; do
  curl -fL --retry 3 "https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx/resolve/master/$f" -o "sensevoice/$f" || exit 1
done
curl -fL https://raw.githubusercontent.com/QwenAudio/SenseVoice/main/web/example/chapters.mp4 -o sample.mp4
bili2text tx sample.mp4 --provider sensevoice --model ./sensevoice </dev/null
cat .b2t/transcripts/original/*.txt
```

CPU 实测样例输出为“这并不是告别，这是一个篇章的结束，也是新篇章的开始。” 换自己的视频时，只需把 `bili2text tx` 命令中的文件名替换成视频路径。注意 `--model` 接受的是放着四个文件的**目录**。重定向标准输入可以跳过本次交互配置。每份转写结果保存在 `.b2t/transcripts/original/`。

## Voxtype

**本地转写 WAV，无需 Python。** 安装 [Voxtype 2.0](https://github.com/peteonrails/voxtype/releases/tag/v2.0.0)，将 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 保存到当前目录。在 Bash 中执行以下命令。首次下载模型需要联网，默认模型保持不变。

```bash
model=SenseVoiceSmall-Q8_0.gguf
voxtype setup --download --model "$model"
voxtype --model "$model" --gguf-backend cpu transcribe --plain speech-sample.wav
```

在 Linux x86-64 上，示例输出为“欢迎大家来体验达摩院推出的语音识别模型”。转写自己的录音时，替换最后一行的 WAV 文件名即可。SenseVoice 支持普通话、粤语、英语、日语和韩语。要试用中英双语的 Paraformer，把第一行改为 `model=paraformer-zh-Q8_0.gguf`，再运行整段命令。

**从 1.x 升级时**，这两款模型都需要改用 GGUF。运行 `voxtype setup migrate` 可迁移原有的 ONNX 配置。已有的 `[inference] device` 设置优先于 `--gguf-backend`。

## Handy

[Handy v0.10.3](https://github.com/cjpais/Handy/releases/tag/v0.10.3) 是社区独立维护的桌面听写工具，支持 Windows、macOS 和 Linux。语音识别在本机完成，无需安装 Python、启动服务或申请 API 密钥。

1. 选择要说的语言，在 **选择语音模型** 页面点击 **显示全部 … 个模型**。已完成设置的用户可以直接在 **模型** 中搜索。
2. 只需下载一个模型。普通话、英语或日语可选 [Fun-ASR Nano](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L999-L1030)，阿拉伯语、粤语或韩语可选 [Fun-ASR Nano Multilingual](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L741-L800)，每个约 850 MiB。想节省空间可选约 241 MiB 的 [SenseVoice Small](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L1365-L1397)，支持上面除阿拉伯语以外的五种语言。
3. 完成设置后，点进空白笔记，按住 Handy 显示的快捷键说话，松开后查看文字。如果使用切换模式，按一次开始，再按一次停止。文字没贴上时，可以从 **历史记录** 复制。
4. 也可以选择英语，保存[这段 7 秒的英文 MP3](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master/example/en.mp3)，在 **历史记录 → 转录文件** 中打开它。查看末尾是否有 “pieces of gold”。

遇到[不支持的语言（状态码 10）](https://github.com/handy-computer/transcribe.cpp/issues/339#issuecomment-8124808768)时，先核对当前模型的语言列表。例如，MLT-Nano 在不指定语种时可以转写部分西班牙语样本，但会拒绝 `es`。需要明确指定西班牙语时，可切换到 **Whisper Small** 并选择 **Spanish**。

保持 **后处理** 关闭，可避免把文本发送给远程润色服务。Handy 会把录音和文字保存在本机 **历史记录** 中，你可以在那里删除它们。

三款默认 Q8_0 模型均已用 Handy 同版的 [transcribe.cpp 0.6.0 引擎](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/Cargo.lock#L7344-L7368) 在 CPU 上实测。桌面操作步骤依据发布版源码核对，未实测快捷键和粘贴操作。

## VoiceInk

已安装 [VoiceInk v2.31](https://github.com/Beingpax/VoiceInk/releases/tag/v2.31) 的 Mac 用户可以直接选择 [SenseVoice Small](https://github.com/QwenAudio/SenseVoice)，无需安装 Python 或启动本地服务。VoiceInk 需要 [macOS 15 或更新系统](https://github.com/Beingpax/VoiceInk/blob/v2.31/README.md#requirements)。

1. 打开 **AI Models → Local**，选择 [SenseVoice Small](https://github.com/Beingpax/VoiceInk/blob/v2.31/VoiceInk/Features/ModelLibrary/State/ModelCatalog.swift#L104-L110)，点击 **Download**，等待约 253 MB 的模型下载完成。
2. 在 **Modes → New Mode** 中给模式命名，在 **Transcription → Model** 选择 SenseVoice Small。关闭 **AI Enhancement** 以查看原始文本，保存并启用这个模式。
3. 保存[七秒英语样音](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master/example/en.mp3)。打开 **Transcribe → Choose Files**，选中录音，确认使用刚保存的模式，再点击 **Start**。检查结果中是否提到了“50 pieces of gold”。

以上步骤依据该版本的界面源码整理。我们在 Linux CPU 上使用[同一份模型权重](https://github.com/Beingpax/VoiceInk/blob/v2.31/VoiceInk/Infrastructure/Providers/Transcription/TranscribeCpp/TranscribeCppModelCatalog.swift#L142-L152)转写了普通话、粤语、英语、日语和韩语样音，尚未在 macOS 客户端复测。

## CapsWriter-Offline

在 Windows 10 或更高版本（x64）上，可用这款由第三方独立维护的应用，通过 Fun-ASR-Nano 在本机生成字幕。

1. 下载 [CapsWriter-Offline v2.6 完整包](https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/v2.6)。带 Client 的包不含服务端。安装 [VC++ 运行库和 FFmpeg](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/docs/环境依赖安装说明.md)，将 `ffmpeg` 加入 `PATH`。
2. 从 [Models](https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/models) 下载 `Fun-ASR-Nano-GGUF.zip`。解压后确认 [`models/Fun-ASR-Nano/Fun-ASR-Nano-GGUF/`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_server.py#L69-L74) 下有两个 ONNX 文件、GGUF 解码器和 `tokens.txt`。
3. 在 [`config_server.py`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_server.py#L12-L17) 中，将 `ServerConfig.model_type` 从默认的 `'qwen_asr'` 改为 `'fun_asr_nano'`。仅在本机使用时，将 `ServerConfig.addr` 设为 `'127.0.0.1'`，并在 [`config_client.py`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_client.py#L61) 中设 `llm_enabled = False`，关闭可选的文本润色。
4. 把测试文件复制到空目录，避免覆盖同名文件。启动 `start_server.exe`，再把[音视频文件拖到 `start_client.exe` 图标上](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/docs/文件转录功能如何使用.md#L13-L34)。以 `talk.mp4` 为例，默认在原目录生成 `talk.srt`、`talk.txt` 和 `talk.json`。

## 语音 Agent 与应用

| 项目 | 已集成能力 | 从这里开始 |
|---|---|---|
| [recording-inbox](https://github.com/chenmozhe008/recording-inbox) | 面向飞书/Lark 录音归档的自托管工作流，在 macOS 或 Windows 本地运行 SenseVoiceSmall，再把结构化会议纪要和带时间戳全文发布回飞书。可恢复流水线已用于多小时录音，并有真实纯 CPU 推理验证和跨平台 mocked CI。 | [项目指南](https://chenmozhe008.github.io/recording-inbox/)、[macOS 安装](https://github.com/chenmozhe008/recording-inbox/blob/master/docs/setup-macos.md) 和 FunASR showcase [#3294](https://github.com/modelscope/FunASR/issues/3294)。 |
| [Pipecat](https://github.com/pipecat-ai/pipecat) | 面向语音和多模态 Agent pipeline 的本地 `FunASRSTTService`，底层使用 SenseVoice，并提供转写与语音 Agent 示例。 | [FunASR 服务文档](https://docs.pipecat.ai/api-reference/server/services/stt/funasr)、[转写示例](https://github.com/pipecat-ai/pipecat/blob/main/examples/transcription/transcription-funasr.py)、[语音 Agent 示例](https://github.com/pipecat-ai/pipecat/blob/main/examples/voice/voice-funasr.py) 和已合并 [#4844](https://github.com/pipecat-ai/pipecat/pull/4844)。 |
| [xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server) | 默认本地 ASR provider 使用 FunASR + SenseVoiceSmall；识别语种可设为 `auto`、`zh`、`en`、`ja`、`ko` 或 `yue`，同时也提供独立 FunASR runtime server provider。 | [Provider 实现](https://github.com/xinnan-tech/xiaozhi-esp32-server/blob/main/main/xiaozhi-server/core/providers/asr/fun_local.py)、[配置](https://github.com/xinnan-tech/xiaozhi-esp32-server/blob/main/main/xiaozhi-server/config.yaml) 和已合并 [#3255](https://github.com/xinnan-tech/xiaozhi-esp32-server/pull/3255)。 |
| [AutoSubs](https://github.com/tmoroney/auto-subs) | 面向 DaVinci Resolve、Premiere 和 After Effects 字幕生成的端侧 int8 ONNX SenseVoice 引擎。 | [SenseVoice 模型说明](https://github.com/tmoroney/auto-subs#sensevoice)、[引擎源码](https://github.com/tmoroney/auto-subs/blob/main/AutoSubs-App/src-tauri/crates/transcription-engine/src/engines/sense_voice.rs) 和已合并 [#629](https://github.com/tmoroney/auto-subs/pull/629)。 |
| [TMSpeech](https://github.com/jxlpzqc/TMSpeech) | Windows 会议字幕与翻译工具，可通过外部命令识别器运行 Fun-ASR-Nano INT8。Silero VAD 先完成语音段切分再调用 Nano 解码，同时保留原有低成本 C# 流式识别器。 | [Fun-ASR-Nano 配置](https://github.com/jxlpzqc/TMSpeech/blob/master/README.md#%E4%BD%BF%E7%94%A8-fun-asr-nano)、[识别器源码](https://github.com/jxlpzqc/TMSpeech/blob/master/external_recognizer/simulate-streaming-funasr-nano.py) 和已合并 [#110](https://github.com/jxlpzqc/TMSpeech/pull/110)。 |
| [妙幕 / SmartSub](https://github.com/buxuku/SmartSub) | 跨平台本地转写、字幕翻译、配音与视频导出桌面应用。其离线 FunASR 引擎通过内置 sherpa-onnx 运行 SenseVoice 和 Paraformer，并提供应用内模型下载与文件夹导入。 | [项目 README](https://github.com/buxuku/SmartSub#readme)、[FunASR 资源面板](https://github.com/buxuku/SmartSub/blob/main/renderer/components/resources/FunasrModelSection.tsx) 和已合并的下载恢复引导 [#392](https://github.com/buxuku/SmartSub/pull/392)。 |
| [clowder-ai](https://github.com/zts212653/clowder-ai) | 本地 AI 服务启动器；`whisper-stt` 服务位现在包含 Qwen3-ASR 作为 backend model variant，让本地 ASR 安装入口保持可见，同时不再新增一个独立语音服务。 | [服务 manifest](https://github.com/zts212653/clowder-ai/blob/main/packages/cli/src/services/service-manifest.ts)、[推荐矩阵](https://github.com/zts212653/clowder-ai/blob/main/packages/cli/src/services/recommendation-matrix.yaml) 和已合并 [#1083](https://github.com/zts212653/clowder-ai/pull/1083)。 |
| [蛐蛐 / QuQu](https://github.com/yan5xu/ququ) | 中文桌面语音转文字工作流，也是 Wispr Flow 的开源替代方案；内置本地 FunASR Paraformer pipeline、`funasr_server.py`、VAD、标点恢复，并可接入 LLM 文本优化。 | [项目 README](https://github.com/yan5xu/ququ#readme)、[FunASR server](https://github.com/yan5xu/ququ/blob/main/funasr_server.py) 和 [package metadata](https://github.com/yan5xu/ququ/blob/main/package.json)。 |
| [OpenLess](https://github.com/Open-Less/openless) | macOS 与 Windows 开源语音输入应用；统一 Bailian ASR provider 暴露 Fun-ASR-Flash 录音文件转写，并与实时 ASR 选项一起服务于光标听写和 AI prompt 工作流。 | [项目 README](https://github.com/Open-Less/openless#readme)、[DashScope multimodal ASR provider](https://github.com/Open-Less/openless/blob/beta/openless-all/app/src-tauri/src/asr/dashscope_multimodal.rs)、[provider settings copy](https://github.com/Open-Less/openless/blob/beta/openless-all/app/src/i18n/zh-CN.ts) 和已合并 [#793](https://github.com/Open-Less/openless/pull/793)。 |
| [OmniVoice Studio](https://github.com/debpalash/OmniVoice-Studio) | 本地语音克隆、配音、听写和有声书应用；既可通过 OpenAI 兼容远程 ASR backend 连接自托管 FunASR/SenseVoice 服务，也提供原生 FunASR/SenseVoice + CAM++ 路径，让整段录音里的 speaker identity 保持一致。 | [OpenAI 兼容 ASR 指南](https://github.com/debpalash/OmniVoice-Studio/blob/main/docs/engines/openai-compatible-asr.md)、[FunASR backend](https://github.com/debpalash/OmniVoice-Studio/blob/main/backend/services/asr_backend.py)、已合并 [#1003](https://github.com/debpalash/OmniVoice-Studio/pull/1003) 和已合并 [#1167](https://github.com/debpalash/OmniVoice-Studio/pull/1167)。 |
| [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) | 使用 Fun-ASR-Nano、SenseVoice 和经典 FunASR 模型完成数据集预处理与 WebUI 转写。已合并的 Qwen3 依赖修复要求 `Transformers >=4.51,<5`，避免 Nano 转写开始前触发 `KeyError: qwen3`。 | [`funasr_asr.py`](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/tools/asr/funasr_asr.py)、runtime fallback [#2801](https://github.com/RVC-Boss/GPT-SoVITS/pull/2801)、backend 文档 [#2803](https://github.com/RVC-Boss/GPT-SoVITS/pull/2803) 和已合并 Transformers 修复 [#2824](https://github.com/RVC-Boss/GPT-SoVITS/pull/2824)。 |
| [AudioNotes](https://github.com/harry0703/AudioNotes) | 将音视频内容提取为结构化 Markdown 笔记，并把 Fun-ASR-MLT-Nano 路由到 Fun-ASR Nano 推理配置，保留 cache、batch size 和列表式 hotwords。 | [项目 README](https://github.com/harry0703/AudioNotes#readme)、[FunASR 服务](https://github.com/harry0703/AudioNotes/blob/main/app/services/asr_funasr.py) 和已合并 [#65](https://github.com/harry0703/AudioNotes/pull/65)。 |
| [Stet](https://github.com/DengNaichen/Stet) | macOS 本地听写应用，内置 in-process Fun-ASR Nano 引擎；其 universal static runtime 源自 FunASR `llama.cpp` 路径，并通过 Settings 管理 encoder、decoder、VAD 下载，支持 runtime 复用和个人词典 hotwords。 | [FunASR package 说明](https://github.com/DengNaichen/Stet/blob/main/Packages/StetEngine/Vendor/FunASRPackage/README.md)、[Fun-ASR Nano spec](https://github.com/DengNaichen/Stet/blob/main/specs/009-fun-asr-nano/spec.md) 和已合并 release [#44](https://github.com/DengNaichen/Stet/pull/44)。 |
| [NarratoAI](https://github.com/linyqh/NarratoAI) | AI 视频解说与剪辑应用，可通过 OpenAI 兼容转写 endpoint，把字幕生成连接到自托管 FunASR 服务。 | [FunASR 字幕服务](https://github.com/linyqh/NarratoAI/blob/main/app/services/fun_asr_subtitle.py)、[配置示例](https://github.com/linyqh/NarratoAI/blob/main/config.example.toml) 和已合并 [#259](https://github.com/linyqh/NarratoAI/pull/259)。 |
| [Buzz](https://github.com/chidiwilliams/buzz) | 用桌面应用给本地视频生成 SRT 和 VTT 字幕。 | [本机 SenseVoice 设置](./buzz_zh.md) |
| [VideoCaptioner](https://github.com/WEIFENG2333/VideoCaptioner) | 用本机 SenseVoice 生成 SRT，校对后给 MP4 添加可开关的字幕轨。 | [命令行用法](./agent_integration_zh.md#videocaptioner) |
| [wyoming-faster-whisper](https://github.com/OHF-Voice/wyoming-faster-whisper) | [在 Home Assistant 中接入 SenseVoiceSmall](./home_assistant_zh.md)。使用 Whisper 应用或在 Linux CPU 上运行 Wyoming 服务，支持普通话、粤语、英语、日语和韩语。 | [FunASR handler](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/funasr_handler.py)、[模型注册](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/models.py) 和已合并 [#95](https://github.com/OHF-Voice/wyoming-faster-whisper/pull/95)。 |
| [Dify FunASR 插件](https://marketplace.dify.ai/plugin/langgenius/funasr) | 安装官方语音转写插件，将服务地址设为插件能访问的地址。若同一 Docker 网络中的服务名为 `funasr`，可填 `http://funasr:8000/v1`。默认选择 `sensevoice`，也可按服务端模型选择 `paraformer`、`paraformer-en` 或 `fun-asr-nano`。预置模型的单文件上限为 25 MB。 | [官方插件源码](https://github.com/langgenius/dify-official-plugins/tree/main/models/funasr)、[provider 实现](https://github.com/langgenius/dify-official-plugins/blob/main/models/funasr/provider/funasr.py)、[0.1.4 配置说明](https://github.com/langgenius/dify-official-plugins/blob/910192dc6d7f05b557fca1dac77bfeb5870adaaf/models/funasr/README.md)及[初始集成](https://github.com/langgenius/dify-official-plugins/pull/3281)和[预置模型更新](https://github.com/langgenius/dify-official-plugins/pull/3498)。 |
| [Langflow](https://github.com/langflow-ai/langflow) | 通过已发布的 `lfx-bundles` 添加 **FunASR Transcription**，上传录音，用本地 SenseVoice 服务得到文字。 | [用样音试跑](../examples/openai_api/WORKFLOWS_zh.md#langflow) · [lfx-bundles](https://pypi.org/project/lfx-bundles/) · [#14225](https://github.com/langflow-ai/langflow/pull/14225) |
| [RAGFlow](https://github.com/infiniflow/ragflow) | RAG 与 Agent 平台，提供本地 FunASR / SenseVoice speech-to-text provider，适合自托管文档和媒体摄取工作流；同时可通过 Tongyi-Qianwen provider 使用托管 Fun-ASR-Flash speech-to-text。 | [Provider 注册](https://github.com/infiniflow/ragflow/blob/v1.1.0/internal/entity/models/funasr.go)、[模型目录](https://github.com/infiniflow/ragflow/blob/v1.1.0/conf/models/funasr.json)、已合并 [#16473](https://github.com/infiniflow/ragflow/pull/16473) 和已合并 [#16844](https://github.com/infiniflow/ragflow/pull/16844)。 |
| [LiveTalking](https://github.com/lipku/LiveTalking) | 实时交互数字人服务，包含本地 FunASR/SenseVoice ASR server 路径；已合并修复会串行化共享模型访问，避免并发请求在懒加载模型或 `generate()` 时竞争。 | [ASR server](https://github.com/lipku/LiveTalking/blob/main/server/asr_server.py)、[项目 README](https://github.com/lipku/LiveTalking#readme) 和已合并 [#611](https://github.com/lipku/LiveTalking/pull/611)。 |
| [Sokuji](https://github.com/kizuna-ai-lab/sokuji) | 实时语音翻译应用，本地推理 sidecar 支持通过 FunASR 使用 GPU-native SenseVoice，并在内置模型目录中提供离线 CPU/GPU Fun-ASR-Nano 与 Fun-ASR-MLT-Nano ASR。 | [Sidecar 模型目录](https://github.com/kizuna-ai-lab/sokuji/blob/main/sidecar/sokuji_sidecar/catalog.py)、[native model catalog](https://github.com/kizuna-ai-lab/sokuji/blob/main/src/lib/local-inference/native/nativeCatalog.ts)、已合并 [#268](https://github.com/kizuna-ai-lab/sokuji/pull/268)、已合并 [#270](https://github.com/kizuna-ai-lab/sokuji/pull/270) 和已合并 [#329](https://github.com/kizuna-ai-lab/sokuji/pull/329)。 |
| [SayIt](https://github.com/crosswk/SayIt) | 本地语音输入助手，提供 FunASR 与 SenseVoice ASR 模式；已合并的热词说明明确哪些模式支持 FunASR hotwords，帮助用户在录音前选择正确 backend。 | [项目 README](https://github.com/crosswk/SayIt#readme)、[ASR package](https://github.com/crosswk/SayIt/tree/main/packages/asr) 和已合并 [#23](https://github.com/crosswk/SayIt/pull/23)。 |
| <a id="votype"></a>[VoType](https://github.com/stillcuriouscat/votype) | Ubuntu 24.04、26.04 上的语音输入：按一下快捷键开始，再按一下把文字输入到光标处。VoType 默认安装别的识别程序；要改用 SenseVoice，先启动 `funasr-server`，再在 VoType 设置页的 “Primary ASR service” 里填地址 `http://127.0.0.1:8000/v1`、模型 `sensevoice`。 | [安装](https://github.com/stillcuriouscat/votype/blob/v2.0.0/README.md#install-and-upgrade)、[换识别程序](https://github.com/stillcuriouscat/votype/blob/v2.0.0/README.md#use-another-speech-recognizer)和[请求格式](https://github.com/stillcuriouscat/votype/blob/v2.0.0/docs/reference.md#external-services)。 |
| [VocaLinux](https://github.com/jatinkrmalik/vocalinux) | Linux 离线语音输入应用，可通过 remote ASR engine 连接自托管 FunASR 或 SenseVoice OpenAI 兼容 endpoint。 | [Remote ASR 指南](https://github.com/jatinkrmalik/vocalinux/blob/main/docs/HTTP_REMOTE.md)、[recognition manager](https://github.com/jatinkrmalik/vocalinux/blob/main/src/vocalinux/speech_recognition/recognition_manager.py) 和已合并 [#468](https://github.com/jatinkrmalik/vocalinux/pull/468)。 |
| [VocoType-linux](https://github.com/LeonardNJU/VocoType-linux) | Linux 桌面听写工作流，其 IBus 集成可运行 FunASR 支持的 system Python ASR runtime；已合并的验证修复让桌面输入路径可复现，不再依赖交互式 shell 环境。 | [项目 README](https://github.com/LeonardNJU/VocoType-linux#readme)、[IBus engine](https://github.com/LeonardNJU/VocoType-linux/tree/main/ibus_engine) 和已合并 [#32](https://github.com/LeonardNJU/VocoType-linux/pull/32)。 |
| [TranscriptionSuite](https://github.com/homelab-00/TranscriptionSuite) | 本地私有 speech-to-text 桌面/server 应用，提供 SenseVoice/FunASR backend、OpenAI 兼容音频路由和 CAM++ 说话人分离支持。 | [SenseVoice backend](https://github.com/homelab-00/TranscriptionSuite/blob/main/server/backend/core/stt/backends/sensevoice_backend.py)、[OpenAI audio route](https://github.com/homelab-00/TranscriptionSuite/blob/main/server/backend/api/routes/openai_audio.py)、已合并 [#198](https://github.com/homelab-00/TranscriptionSuite/pull/198) 和已合并 [#201](https://github.com/homelab-00/TranscriptionSuite/pull/201)。 |

## 模型服务与 Runtime

| 项目 | 已集成能力 | 从这里开始 |
|---|---|---|
| [Xinference](https://github.com/xorbitsai/inference) | 通过 Xinference 统一推理 API 提供 SenseVoiceSmall、Fun-ASR-Nano-2512 和 Fun-ASR-MLT-Nano-2512 内置音频模型规格。 | [音频模型规格](https://github.com/xorbitsai/inference/blob/main/xinference/model/audio/model_spec.json) 和已合并 [#5140](https://github.com/xorbitsai/inference/pull/5140) 中的 FunASR 1.3 兼容性更新。 |
| [MLX Audio](https://github.com/Blaizzy/mlx-audio) | 面向 Apple Silicon 的原生 MLX Fun-ASR-Nano 转换与转写路径，覆盖 Python、CLI 和 OpenAI 兼容的 `POST /v1/audio/transcriptions`，支持语种提示与 hotwords/context。当前公开 checkpoint 路径仅转写、无时间戳；VAD 与说话人分离需要在外部完成。 | [Fun-ASR-Nano 模型指南](https://github.com/Blaizzy/mlx-audio/blob/main/docs/models/stt/fun-asr-nano.md)、[服务端指南](https://github.com/Blaizzy/mlx-audio/blob/main/docs/guides/web-ui-api-server.md) 和 hotword 支持已合并 [#885](https://github.com/Blaizzy/mlx-audio/pull/885)。 |
| [OpenMAIC](https://github.com/THU-MAIC/OpenMAIC) | 在自部署的互动课堂中使用本地语音识别。 | [语音配置和录音测试](#openmaic) · [#1044](https://github.com/THU-MAIC/OpenMAIC/pull/1044) |
| [Optimum Intel](https://github.com/huggingface/optimum-intel) | 通过 Hugging Face Optimum Intel 支持 Fun-ASR 模型的 OpenVINO 导出与推理，包括 FunASR 专用 modeling 代码以及 ASR、export、quantization 覆盖。 | [FunASR OpenVINO modeling](https://github.com/huggingface/optimum-intel/blob/main/optimum/intel/openvino/modeling_funasr.py)、[模型目录](https://github.com/huggingface/optimum-intel/blob/main/docs/source/openvino/models.mdx) 和已合并 [#1801](https://github.com/huggingface/optimum-intel/pull/1801)。 |
| [OpenVINO Notebooks](https://github.com/openvinotoolkit/openvino_notebooks) | OpenVINO 官方 FunASR-Nano 教程资料，包含 helper 代码和 NPU device 修复，方便用户在 Intel 加速路径上运行 notebook。 | [FunASR-Nano notebook](https://github.com/openvinotoolkit/openvino_notebooks/tree/latest/notebooks/funasr-nano)、[OpenVINO FunASR helper](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/notebooks/funasr-nano/ov_funasr_helper.py)、已合并 [#3497](https://github.com/openvinotoolkit/openvino_notebooks/pull/3497) 和 NPU 修复 [#3517](https://github.com/openvinotoolkit/openvino_notebooks/pull/3517)。 |
| [SGLang Omni](https://github.com/sgl-project/sglang-omni) | 面向 omni models 的 multi-stage pipeline runtime，已内置 Fun-ASR 与 MOSS-Transcribe-Diarize 支持、OpenAI 兼容服务、cookbook 文档、benchmark 任务和格式化输出测试。 | [Fun-ASR cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/fun_asr.md)、[Fun-ASR 模型 runtime](https://github.com/sgl-project/sglang-omni/tree/main/sglang_omni/models/fun_asr)、已合并 Fun-ASR [#1078](https://github.com/sgl-project/sglang-omni/pull/1078) 和 [#1079](https://github.com/sgl-project/sglang-omni/pull/1079)，以及已合并的原生 MOSS pipeline 与 H100 验证 [#914](https://github.com/sgl-project/sglang-omni/pull/914)。 |
| [Fun-ASR-vLLM](https://github.com/yuekaizhang/Fun-ASR-vllm) | 面向 Fun-ASR-Nano 和 Fun-ASR-MLT-Nano 的社区 vLLM 推理实现，包含批量评测和 NVIDIA Triton 部署。 | [安装与 Benchmark](https://github.com/yuekaizhang/Fun-ASR-vllm#readme) 和已合并 [#20](https://github.com/yuekaizhang/Fun-ASR-vllm/pull/20) 中的确定性 ASR 解码修复。 |
| [vad-burn](https://github.com/di-osc/vad-burn) | 纯 Rust FSMN VAD 推理与 Python binding，支持离线、流式和纯 CPU 模式。 | [项目 README](https://github.com/di-osc/vad-burn#readme) 和 FunASR showcase [#3106](https://github.com/modelscope/FunASR/issues/3106)。 |

## 发现入口

| 项目 | 已集成能力 | 从这里开始 |
|---|---|---|
| [awesome-python](https://github.com/vinta/awesome-python) | SenseVoice 已收录到大型 Python 资源目录的 Speech Recognition 部分，方便 Python 开发者发现本地多语种 ASR。 | [项目 README](https://github.com/vinta/awesome-python#readme) 和已合并 [#3246](https://github.com/vinta/awesome-python/pull/3246)。 |
| [speech-trident](https://github.com/ga642381/speech-trident) | SenseVoice 已收录到 speech/audio language models 目录，面向语音 LLM、representation learning 和 codec model 读者。 | [项目 README](https://github.com/ga642381/speech-trident#readme) 和已合并 [#31](https://github.com/ga642381/speech-trident/pull/31)。 |
| [voiceai](https://github.com/mahimairaja/voiceai) | 面向 Voice AI agent builder 的资源地图，在 Speech-to-text (STT / ASR) 部分同时收录 FunASR 和 SenseVoice，帮助开发者发现自托管本地 ASR 与多语种语音理解选项。 | [英文 README](https://github.com/mahimairaja/voiceai#readme)、[中文 README](https://github.com/mahimairaja/voiceai/blob/main/README_zh.md) 和已合并 [#16](https://github.com/mahimairaja/voiceai/pull/16)。 |
| [Large-Audio-Models](https://github.com/liusongxiang/Large-Audio-Models) | 面向音频领域 foundation model 的资源目录，已收录 FunAudioLLM 语音理解与生成论文及 SenseVoice 代码入口，方便语音、歌声和音乐模型读者发现项目。 | [项目 README](https://github.com/liusongxiang/Large-Audio-Models#readme) 和已合并 [#26](https://github.com/liusongxiang/Large-Audio-Models/pull/26)。 |
| [Neural-Codec-and-Speech-Language-Models](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models) | 面向 neural codec、TTS 和 speech language model 的资源目录，已同时收录 Fun-ASR-Nano 与 SenseVoice，方便对比 ASR 和语音理解模型的读者发现项目。 | [项目 README](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models#readme) 和已合并 [#4](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models/pull/4)。 |
| [awesome-LLM-resources](https://github.com/WangRongsheng/awesome-LLM-resources) | 中文 LLM 资源目录，已在 STT / ASR 资源中收录 FunASR 和 SenseVoice，为多模态与语音工具读者提供另一个维护中的发现入口。 | [项目 README](https://github.com/WangRongsheng/awesome-LLM-resources#readme) 和已合并 [#162](https://github.com/WangRongsheng/awesome-LLM-resources/pull/162)。 |

## 采用社区集成前

- 按上游项目的安装和发布说明操作，不要假设其依赖版本与 FunASR `main` 完全一致。
- 用计划部署的模型、语种、音频格式和硬件路径做一次真实验证。
- 应用或 adapter 问题优先反馈给集成项目；可复现的 FunASR 核心模型或 runtime 问题反馈到 [FunASR issues](https://github.com/modelscope/FunASR/issues)。

## 收录你的项目

如果你维护了 FunASR 集成，请提交 [showcase issue](https://github.com/modelscope/FunASR/issues/new?template=showcase.md)，并提供：

- 仓库链接和维护状态
- 支持的 FunASR 模型或 runtime 路径
- 安装方式和最小使用示例
- 已合并改动、正式发布、benchmark 或其他可复现验证
- 官方、社区维护或实验性项目的明确说明
