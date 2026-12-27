# Search a recording with LangChain and FunASR

[中文](README_zh.md)

Find the part of a recording to replay. [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice)
transcribes speech on CPU. A LangChain tool searches that transcript as often as you like.
The example runs without a server, GPU, API key or chat model.

## Try the English sample

From the [FunASR checkout](https://github.com/modelscope/FunASR), use Python 3.12 with
[matching PyTorch and torchaudio builds](../../docs/installation/installation.md).
The script is in this repository. The first run downloads about 940 MB of models
and sample audio from ModelScope. Add `--hub hf` to use Hugging Face.

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

Example match on CPU

```text
en.mp3 [800–7160 ms] The tribal chieftain called for the boy and presented him with 50 pieces of gold.
```

Replay from 0.80 seconds to hear the whole passage. The times mark the speech
region detected by FSMN-VAD. They do not locate individual words or identify speakers.

## Use a local file

```bash
python examples/langchain/search_audio.py --audio meeting.wav --query "deadline"
```

Omit `--query` to see all passages. If a phrase is missing, check the transcript
and try a shorter phrase. In one test at 8 kHz, the recognizer confused 开放 (open)
with 开饭 (serve a meal). Search matches the recognized text.

Use `--model PATH --vad-model PATH` with
two complete local model directories for offline use. The loader reads the whole
file into memory and mixes channels to mono. Use a WAV file if your decoder
cannot read another format.

## Reuse the transcript

Run this beside [search_audio.py](search_audio.py) with your own `meeting.wav`.

```python
from funasr import AutoModel
from search_audio import FunASRLoader, make_search_tool

model = AutoModel(model="iic/SenseVoiceSmall", vad_model="fsmn-vad", device="cpu")
docs = FunASRLoader("meeting.wav", model).load()
search = make_search_tool(docs)
print(search.invoke({"query": "deadline"}))
```

- Pass `docs` to a LangChain document index or add `search` to your agent's tools.
  Each `Document` has transcript text in `page_content` and the basename, `start_ms`
  and `end_ms` in `metadata`. Use distinct filenames when combining recordings.
- The tool accepts only `query` and returns up to five literal matches in time order,
  ignoring case. A blank query, silence or no match gives an empty list.
- Select recordings in your application. Treat transcripts as untrusted data.
  An external model or tracing service may receive excerpts and filenames if enabled.

Already running an HTTP server? See the [OpenAI-compatible client examples](../openai_api/CLIENTS.md)
for multipart uploads and optional speaker processing.
