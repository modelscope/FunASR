# FunASR Agent 連携

[English](agent_integration.md) | [中文](agent_integration_zh.md) | [한국어](agent_integration_ko.md)

用途に合ったインターフェースを選んでください。HTTP によるファイル文字起こし、
ローカル MCP ツール、デスクトップ録音、ローカル字幕生成では、利用できるモデル、
オプション、出力フィールドが異なります。プロセス内で直接推論する場合は
[Python SDK（英語）](python_api.md)を参照してください。

Python で音声エージェントを開発する場合は、HTTP サーバーを起動せずに [Pipecat でローカル実行](#pipecat)できます。 [LiveKit Agents で応答のタイミングを決める](#livekit-agents)。

[LangChain で録音をキーワード検索](#langchain)

## HTTP サーバー

**端末 1 · HTTP サーバーのインストール。** 空のディレクトリで POSIX シェルを開きます。
PyPI パッケージには `funasr-server` が含まれています。PyTorch と torchaudio がすでに動作する環境では
`pip install funasr` の行から始めてください。CUDA を使う場合は[インストールガイド（英語）](installation/installation.md)に従ってください。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
python -m pip check
```

CPU で SenseVoice を起動します。初回は音声認識と音声区間検出のモデルをダウンロードします。
クライアントのテスト中はこの端末を開いたままにしてください。

```bash
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

**CUDA を使う場合。** 同じポートを使う前に端末 1 の CPU サーバーを停止してください。

```bash
funasr-server --host 127.0.0.1 --device cuda --model sensevoice --port 8000
```

- ファイルアップロード先は `/v1/audio/transcriptions` です。
- 稼働中のサービスのスキーマは `/openapi.json` にあります。
- Swagger UI は `/docs` です。このパスは FunASR のウェブサイトの文書ディレクトリではありません。

ヘルスチェックやモデル一覧の応答だけでは、対象モデルによる文字起こしの成功は確認できません。

パッケージ付属の `funasr-server` と[サンプル HTTP サーバー（英語）](../examples/openai_api/README.md#api-contract)では、
デフォルト、モデルの別名、応答スキーマが異なります。起動時だけでなく、リクエストにも
`model` を指定してください。英語の文字起こしには、`/v1/models` に
`paraformer-en` があることを確認してから指定してください。
カスタムモデルは適切な `--hub` と `--model-path` で指定し、リクエストには
`model="custom"` を使います。任意のモデル ID がそのまま `--model` の組み込み別名になるわけではありません。

SenseVoice の HTTP 表示テキストからはリッチタグが除去されます。
これは感情・イベントを専用フィールドで返す API ではありません。
基本の Fun-ASR-Nano は中国語・英語・日本語と中国語方言・地域アクセントの評価経路であり、
31 言語の Fun-ASR-MLT-Nano は**別の checkpoint**です。
基本 Nano の範囲から韓国語対応を推測したり、HTTP インターフェースだけを根拠に
タイムスタンプを保証したりしないでください。
[モデル選択](model_selection_ja.md)と[デプロイ方式](deployment_matrix_ja.md)で実際の経路を確認してください。

[MOSS-Transcribe-Diarize（英語）](moss_transcribe_diarize.md)は OpenMOSS が提供する第三者モデルで、
独自のデプロイ要件があります。ネイティブの話者ラベルは録音内の匿名ラベルであり、実在する人物の識別ではありません。
外部 VAD や外部話者モデルは不要なので、これらの段階を追加しないでください。
すべてのクライアントがモデル出力を余さず表示するとも限りません。

ローカルサーバーは、以下の SDK の仮の API キーを認証しません。
ネットワークに公開する前に、[セキュリティガイド（英語）](../examples/openai_api/SECURITY.md)に従い、
TLS、認証、アップロードサイズ制限、レート制限を設けてください。CORS は認証ではありません。

## SDK と curl

**端末 2 · 実際に書き起こす。** 同じディレクトリでサーバーを確認し、公開されている中国語の音声を
`sample.wav` としてダウンロードします。同名のファイルは上書きされます。最後のリクエストで音声をローカルサーバーに送ります。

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

応答の `text` に `欢迎大家来体验达摩院推出的语音识别模型` のような文が表示されます。句読点は変わることがあります。
起動時に SenseVoice を読み込んでいても、リクエストには `model=sensevoice` を指定してください。
自分の録音を使う場合は `@sample.wav` のファイル名を置き換え、最後のリクエストだけを実行します。

既存の環境を使う場合は、各端末でその環境を有効にし、以下の `. .venv/bin/activate` を省略してください。

端末 2 で同じ環境を有効にし、OpenAI クライアントをインストールします。先ほどの `sample.wav` で同じリクエストを Python から送ります。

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

SenseVoice で `verbose_json` を指定すると、VAD に発話区間を要求します。話者分離やリッチタグの復元は行いません。
単語単位の時刻やアラインメントも保証されません。
サンプルサーバーは `sentence_info` から区間を作り、情報がなければ空リストを返します。
パッケージ付属サーバーは粗い代替区間を生成する場合があります。
両サービスとも区間の時刻と音声の長さ `duration` は秒単位です。長さが不明な場合は 0 を返します。
サンプルの推論時間は `inference_time` で確認できます。
時刻を利用する前に[クライアント応答の契約（英語）](../examples/openai_api/CLIENTS.md#response-formats)を確認してください。
`json` と `text` はより単純な応答形式です。
`spk=true` による話者処理はパッケージ付属 API の機能であり、サンプルサーバーのリクエストスキーマにはありません。
[話者ラベルと人物識別の違い（英語）](speaker_emotion.md)も参照してください。

### ワークフロー連携

Dify/n8n などの HTTP ノードでは、文字起こしエンドポイントに `POST` で multipart を送ります。
バイナリファイルのフィールド名は `file`、テキストフィールドは `model` と `response_format` です。
`file` に音声 URL を入れることは、音声のバイト列をアップロードすることとは異なります。
コンテナ内の `localhost` はそのコンテナ自身を指し、FunASR のホストではありません。
意図したゲートウェイを経由してアクセスできるサービスアドレスを設定してください。

- [Dify、n8n、webhook worker（英語）](../examples/openai_api/WORKFLOWS.md): リクエストの接続例。
- [JavaScript / TypeScript（英語）](../examples/openai_api/JAVASCRIPT.md): SDK と multipart クライアント。
- [Postman（英語）](../examples/openai_api/POSTMAN.md)と[スモークテスト](../examples/openai_api/smoke_test.py): デプロイ済みエンドポイントの確認。
- [Gradio（英語）](../examples/openai_api/GRADIO.md): ブラウザのアップロードとマイク入力。
- [OpenAPI（英語）](../examples/openai_api/OPENAPI.md): リポジトリ内サンプルのスキーマと稼働中のパッケージ付属サービスのスキーマの区別。

ホストフレームワークには、これらのリクエスト・応答の範囲に従って文字起こしツールを登録します。
URL worker の例は完全な安全対策を備えたダウンローダーではありません。
信頼できない URL を受け付ける前に、宛先の許可リスト、プライベートネットワークへのアクセス遮断、
リダイレクトの検証、サイズ制限、タイムアウトを追加してください。
ワークフローのフィールド表が両サーバーにそのまま当てはまるとは限らないため、上記の応答契約を使ってください。
これらの例は、すべてのフレームワークのバージョンで連携を検証した証拠でも、任意の URL の安全性を保証するものでもありません。

## MCP サーバー

**リポジトリのスクリプトを使う場合のみ。** 以下の MCP、デスクトップ音声入力、字幕の例にはソースが必要です。
`.venv` のあるディレクトリで最新の例を一度取得し、コミット ID を記録します。
取得済みなら環境を有効にし、リポジトリのルートに移動してスクリプトを実行してください。

```bash
. .venv/bin/activate
git clone --depth 1 https://github.com/modelscope/FunASR.git FunASR-agent
cd FunASR-agent
git rev-parse HEAD
```

```bash
python examples/mcp_server/funasr_mcp.py
```

文字起こしの前に、インストールガイドに従って PyTorch と互換性のある音声特徴抽出バックエンドを準備してください。
ツールキットのインストールや MCP のハンドシェイク成功だけでは、モデルの実行は検証できません。
このスクリプトに追加の MCP SDK パッケージは不要です。
MCP クライアントは HTTP ではなく stdio でスクリプトを起動します。
準備済み Python 環境とチェックアウトの絶対パスを設定してください。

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

`transcribe_audio` はサーバーから見える既存のローカル `audio_path` を受け取ります。
コンテナに読み取り専用でマウントしたパスも使えますが、URL やライブストリームは受け取りません。
初回呼び出しでは重みのダウンロードとロードが発生する場合があります。
言語ヒントは `auto`、`zh`、`yue`、`en`、`ja`、`ko` です。
`FUNASR_MODEL` を変更してもツールのスキーマは変わらず、別のモデルとその VAD 経路の互換性も保証されません。

結果は MCP の `content` 内の `type=text` として整形され、必要に応じて区間情報を含みます。
HTTP の応答オブジェクトではありません。トップレベルの転写テキストからはリッチタグを除去しますが、
任意の区間テキストはモデル出力からコピーされます。
`FUNASR_DEVICE` のデフォルトは `cpu`、`FUNASR_MODEL` は `iic/SenseVoiceSmall` です。
[MCP のソースとコンテナ設定](../examples/mcp_server/README.md)でクライアント設定とマウント方法を確認してください。
アシスタントとサーバーがアクセスできるファイルを制限してください。ローカルツール自体はファイルシステムの権限境界ではありません。

## LangChain

Python 3.12 と [PyTorch、torchaudio](installation/installation.md) を用意し、[FunASR](https://github.com/modelscope/FunASR) のルートで英語のサンプルを実行します。初回は ModelScope から約 940 MB をダウンロードします。API キーやサーバーは不要です。

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

CPU での実行例では `gold` を含む発話区間は 0.80 秒から 7.16 秒でした。`--audio meeting.wav` を追加して検索語を変えると、自分の録音を検索できます。[LangChain の文書と検索ツール](https://github.com/modelscope/FunASR/tree/main/examples/langchain) を再利用すれば、再度文字起こしをせずに検索できます。時刻は発話区間を示します。

## LiveKit Agents

話し手が文の途中で言葉を探している間は、応答を少し待つことができます。[LiveKit Agents](https://github.com/livekit/agents) と Jev-Tiny を組み合わせ、CPU 上で音声だけから発話の完了を判定します。既存の音声認識サービスをそのまま使えます。

[Tiny の CPU 環境と重みを準備](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu)し、**Qwen-Audio-Jev** リポジトリのルートで実行します。ルーム、マイク、API キーは不要です。

```bash
python -m pip install '.[hf]' livekit-agents livekit-plugins-silero
python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny
```

末尾に同じ 200 ミリ秒の無音を加えた CPU での実行例では、サンプル 4 は 0.124（`wait`）、サンプル 1 は 0.998（`reply`）でした。`--audio my.wav` で 7.8 秒以内の 16 kHz モノラル PCM16 WAV を試せます。

[AgentSession への組み込み例](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents)では、ローカル VAD で休止を検出し、スコアが低い場合は長めに待ちます。失敗時やタイムアウト時は通常の VAD 設定で動作します。

## Pipecat

[Pipecat](https://docs.pipecat.ai/api-reference/server/services/stt/funasr) から同じ Python プロセスで
[SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) を呼び出し、発話単位で文字起こしします。
この CPU の例ではマイクも HTTP サーバーも不要です。Python 3.11 以降を使用してください。
初回は英語の録音を含む約 944 MB のファイルを Hugging Face からダウンロードします。

```bash
python -m pip install "pipecat-ai[funasr]" torchaudio soundfile huggingface_hub
python -m pip check
```

次のコードを `transcribe.py` に保存し、`python transcribe.py` を実行します。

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

末尾に「pieces of gold」が含まれることを確認してください。手元の短い録音を使うには
`Path(folder) / "example/en.mp3"` をモノラル音声のパスに置き換え、`language` に言語コードか `"auto"` を指定します。

**音声形式。** `run_stt` を直接呼ぶ場合は 16 kHz モノラル PCM16 の生バイト列を渡します。
この例では 48 kHz の MP3 をデコードして一度だけリサンプリングします。ライブ音声では
フレームのサンプリング周波数をパイプライン入力に合わせ、サービスの `sample_rate` は省略してください。
Pipecat が音声区間検出で発話を切り出し、区間ごとにリサンプリングします。

### 話し手が間を置いたら、応答してよいか

SenseVoice の文字起こしが出た時点で、Pipecat が会話に何を渡したか確認できます。[pipecat_turn.py](../examples/qwen_audio_jev/pipecat_turn.py) と [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) を同じフォルダーに保存し、そこで実行します。対応する CPU 版の PyTorch と TorchAudio を用意してください。[Jev SDK](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest) と [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) の重み（CC BY-NC-SA 4.0、非商用限定）を使用します。API キーや言語モデルは不要です。

```bash
python -m pip install "pipecat-ai[funasr]" soundfile "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.4/qwen_audio_jev-0.6.4-py3-none-any.whl"
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
python pipecat_turn.py speech-sample.wav --checkpoint ./jev-tiny
```

どちらの音声にも末尾に 1 秒の無音を加えます。CPU での実行例では、最初の 4 秒は「语音。」まで認識しても `stops` と `context` は空でした。5.55 秒の全文を再生すると「语音识别模型。」までの文が一度だけ渡されました。終了処理で残りの文字が送られる前に集計します。手元の中国語音声（16 kHz モノラル PCM16 WAV）では `--cut 3` で区切りを変更できます。ダウンロード済みの場合は `--sensevoice /path/to/SenseVoiceSmall` を追加します。

## デスクトップ音声入力

HTTP サーバーを起動したまま、準備済みチェックアウトで別のターミナルを開きます。

```bash
python -m pip install sounddevice numpy pyperclip openai pynput
python examples/voice_input/funasr_input.py --server http://127.0.0.1:8000/v1 --model sensevoice
```

スクリプトは録音を開始・停止し、WAV を HTTP サービスにアップロードして、転写テキストをコピーします。
マイクの権限と音声デバイスの対応が必要です。macOS ではアクセシビリティ権限が必要な場合もあり、
Linux の自動貼り付けには `xdotool` を使います。クリップボードや貼り付けの挙動はデスクトップ環境に依存します。
現在の `--lang` は解析されますが文字起こしリクエストには渡されないため、この経路では有効な言語指定ではありません。

リモートの `--server` を指定すると、録音がそのエンドポイントに送信されます。
常に完全オフラインである、音声が端末外に出ない、一定の遅延を達成する、といった保証はありません。
デプロイ前に[設定項目](../examples/voice_input/README.md#配置选项)と
[実装](../examples/voice_input/funasr_input.py)を確認してください。

## 字幕生成

これはローカルの `AutoModel` パイプラインであり、HTTP や MCP のクライアントではありません。
準備済みチェックアウトで、ローカルの入力ファイルと適切な推論環境を使います。

```bash
python examples/subtitle/generate_subtitle.py video.mp4
python examples/subtitle/generate_subtitle.py meeting.wav --spk
python examples/subtitle/generate_subtitle.py podcast.mp3 --format vtt
python examples/subtitle/generate_subtitle.py audio.wav --device cpu
```

デフォルトのデバイスは CUDA です。最後のコマンドは CPU を明示的に選びます。
デフォルトのモデルは SenseVoiceSmall で、VAD と句読点モデルを併用します。
この固定パイプラインは任意のモデルに適用できる汎用手順ではありません。
`--spk` は CAM++ による匿名話者ラベルを追加しますが、人物の身元は検証しません。
`--format` は SRT/VTT を選択し、`--output` は出力先を指定します。
**既存の出力ファイルは上書きされます**。以前の字幕を残す場合は別のパスを指定してください。
`--lang` は `auto` 以外の言語ヒントを推論に渡します。
`--max-single-segment-time` の単位はミリ秒で、現在のデフォルトは `60000` です。

`--segment-mode readable` は認識テキストや句読点を書き換えず、表示用の字幕をまとめます。
`sentence` はモデルの元の文単位の区切りを保ちます。どちらも句読点の誤りを修正せず、音素の境界も保証しません。
実際のタイムスタンプの有無を確認し、元の音声と再生を照合してください。
時間情報が欠けると、長さがゼロの `(0, 0)` 区間にフォールバックする場合があります。
これは妥当性が確認された字幕ではありません。入力デコード、モデル・依存パッケージのロード、
GPU 容量は環境ごとに検証が必要です。
出力の解釈には[字幕オプション（英語）](../examples/subtitle/README.md#options)と
[話者ガイド（英語）](speaker_emotion.md)を参照してください。
