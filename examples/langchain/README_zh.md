# 用 LangChain 和 FunASR 搜索录音

[English](README.md)

想回听会议里提到某个词的那一段？用 [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice)
在 CPU 上转写一次，后续就能通过 LangChain 工具反复查询。运行示例无需服务器、GPU、API 密钥或聊天模型。

## 先试英文样例

在 [FunASR 仓库](https://github.com/modelscope/FunASR)根目录运行。建议使用 Python 3.12
和[配套的 PyTorch、torchaudio](../../docs/installation/installation_zh.md)。
示例脚本随源码提供。首次运行会从 ModelScope 下载约 940 MB 的模型和录音，加 `--hub hf` 可切换到 Hugging Face。

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

CPU 实测命中结果

```text
en.mp3 [800–7160 ms] The tribal chieftain called for the boy and presented him with 50 pieces of gold.
```

从 0.80 秒开始回听就可以听到整段话。起止时间来自 FSMN-VAD 检测的语音段，不能用来定位单个词或识别说话人。

## 换成自己的录音

```bash
python examples/langchain/search_audio.py --audio meeting.wav --query "截止日期"
```

没有命中时，去掉 `--query` 查看全部片段，也可以试试更短的关键词。搜索只匹配转写文本。例如，
一次 8 kHz 测试中，“开放时间”被识别成了“开饭时间”，搜索“早上”仍可找到这段录音。

离线使用时，用 `--model 路径 --vad-model 路径` 分别指定两个完整模型的本地目录。
脚本会将整个文件读入内存，多声道会混为单声道。解码失败时可以先转成 WAV。

## 重复查询同一份转写

把自己的 `meeting.wav` 放到 [search_audio.py](search_audio.py) 旁边，在该目录运行下面的代码。

```python
from funasr import AutoModel
from search_audio import FunASRLoader, make_search_tool

model = AutoModel(model="iic/SenseVoiceSmall", vad_model="fsmn-vad", device="cpu")
docs = FunASRLoader("meeting.wav", model).load()
search = make_search_tool(docs)
print(search.invoke({"query": "截止日期"}))
```

- 可以将 `docs` 交给 LangChain 文档索引，或将 `search` 加到智能体的工具列表。
  每个 `Document` 的 `page_content` 保存文本，`metadata` 保存文件名和毫秒级起止字段 `start_ms`、`end_ms`。
  合并多份录音时，请使用不同的文件名。
- 工具只接收 `query`，按时间顺序返回前五个包含查询原文的片段，忽略大小写。查询为空、没有语音或没有命中时返回空列表。
- 由应用选择允许访问的录音。请将转写内容当作外部输入，避免执行其中的指令。启用外部模型或跟踪服务后，文件名和片段可能会发送给服务提供方。

已有 HTTP 服务时，可参考 [OpenAI 兼容客户端示例](../openai_api/CLIENTS.md)上传文件或启用说话人处理。
