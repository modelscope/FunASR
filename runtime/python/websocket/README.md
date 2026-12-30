# Python WebSocket speech recognition

Run the server and file client on one CPU machine to see a streaming draft and
its offline correction. The server also supports online-only and offline-only
recognition. See the [deployment guide](https://www.funasr.com/en/deploy/realtime.html)
for a walkthrough.

## Local two-pass example

Open two Bash terminals in the **same parent directory** and activate the same
Python environment in both. Use matching PyTorch and TorchAudio builds. If
you already have a checkout named `FunASR` here, skip the clone command.
The server needs several GB for model downloads on first use.

### Terminal A — install and start the server

```sh
python -m pip install funasr torch torchaudio scipy "websockets>=11"
git clone --depth 1 --filter=blob:none --sparse https://github.com/modelscope/FunASR.git && git -C FunASR sparse-checkout set runtime/python/websocket runtime/funasr_api
python FunASR/runtime/python/websocket/funasr_wss_server.py --host 127.0.0.1 --port 10095 --ngpu 0 --device cpu --certfile ""
```

Wait for `WS server started`. Keep this server on loopback. The empty
`--certfile` disables TLS and pairs with `--ssl 0` on the client.

### Terminal B — check the connection and send the sample

The handshake should print `binary`. The sample uses a WAV file, so it
requires neither a microphone nor PyAudio.

```sh
python - <<'PY'
from websockets.sync.client import connect

with connect("ws://127.0.0.1:10095", subprotocols=["binary"], open_timeout=5) as ws:
    print(ws.subprotocol)
PY
```

```sh
python FunASR/runtime/python/websocket/funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode 2pass --chunk_size "8,8,4" --audio_in FunASR/runtime/funasr_api/asr_example.wav
```

Look for `欢迎大家来体验达摩院推出的语音识别模型` in the final output.
The client appends events to `asr_logs/meeting_0_0/events.jsonl`. Read the
nonempty `2pass-offline` text for the corrected segment. The empty end
acknowledgement is separate. Stop the server with Ctrl+C in terminal A.

## Stream meeting captions as JSON Lines

To build a live transcript, keep the Python server in Terminal A running.
Use [two_pass_gateway.py](two_pass_gateway.py) in Terminal B instead of the
file client. It sends mono, 16 kHz PCM16 WAV audio to the loopback server
at playback speed. It needs the same `websockets` dependency.

```sh
python FunASR/runtime/python/websocket/two_pass_gateway.py FunASR/runtime/funasr_api/asr_example.wav
```

Each output line is one JSON object. The example assigns a segment number
within this recording. In a meeting UI, use the recording and segment number
as the row key. Here is a short simulated correction.

```jsonl
{"event":"partial","segment":1,"text":"门"}
{"event":"partial","segment":1,"text":"门电"}
{"event":"segment","segment":1,"text":"门店"}
{"event":"done"}
```

- **partial** replaces the preview for that row. The example has already
  joined the server's `2pass-online` text fragments.
- **segment** replaces that preview with the `2pass-offline` result.
  If the text is empty, remove just this preview. Keep earlier rows.
- **done** confirms the recording finished. The client asks for an end
  acknowledgement with `{"is_speaking":false,"is_end":true}` and keeps
  reading. A segment's `is_final` alone cannot confirm the recording ended.
  If the client exits without `done`, mark the recording incomplete.

The example passes through `timestamp` and `sentence_info` when present.
Check their time origin before plotting them on a meeting timeline.
`spk_name` and `spk_score` describe a match against enrolled speakers.
Without enrollment, `unknown` can cover multiple people.

To test without a model, run these commands from the parent directory.
If you have a full checkout, skip the sparse-checkout command.

```sh
git -C FunASR sparse-checkout add tests
(cd FunASR && python -m unittest discover -s tests -p test_websocket_two_pass_gateway.py)
```

The tests use a local WebSocket peer with synthetic replies.

**中文**　接入实时会议字幕时，按录音和段号定位同一行。用 `partial` 整行更新预览，
用 `segment` 替换为校正结果。校正文本为空时只撤销本段预览，保留已确认的段落。
收到 `done` 才标记整场完成。连接中断时保留已确认内容，并提示转写未完成。
说话人字段用于匹配已登记的声纹，不能把所有 `unknown` 当成同一个人。

## Use local dictation with client-side voice detection

If your desktop client already decides when each utterance ends, keep one
WebSocket open across turns. This mode connects directly to the Python
server in Terminal A. It does not require New API.

In a second Bash terminal, use Python 3.11+ and choose a new local secret
for the client and listener. Do not reuse a gateway or cloud API key.

```sh
python -m pip install "websockets>=15"
read -rs -p 'Local dictation secret: ' FUNASR_RELAY_KEY && export FUNASR_RELAY_KEY
python FunASR/runtime/python/websocket/new_api_realtime.py --dictation
```

This listener only accepts a WebSocket with a matching Bearer header on
`ws://127.0.0.1:21095/v1/realtime?intent=transcription`. It has no file
upload or model list endpoint. Select a different `--channel-port` if a
gateway channel already uses this port.

For example, the proposed [KiroCrew provider](https://github.com/kirodotdev/KiroCrew/pull/35040)
worked in a local test of its speech module at `67db4682` with these settings.
Check whether your build includes that provider before trying it.

| Client field | Value |
| --- | --- |
| `OPENAI_STT_BASE_URL` | `http://127.0.0.1:21095/v1` |
| `OPENAI_STT_API_KEY` | The local secret above |
| `stt.provider` | `openai_compatible` |
| `stt.openai_model` | `funasr-2pass` |
| `stt.language_code` | `auto` or `zh` |

Send this first and wait for `session.updated`. The local models determine
the languages. The language hint does not switch models.

```json
{
  "type": "session.update",
  "session": {
    "type": "transcription",
    "audio": {
      "input": {
        "format": {"type": "audio/pcm", "rate": 24000},
        "transcription": {"model": "funasr-2pass"},
        "turn_detection": null
      }
    }
  }
}
```

- Send mono PCM16LE in Base64 `input_audio_buffer.append` events. Use
  20–360 ms per message and at most ten minutes per turn.
- Use `input_audio_buffer.clear` to discard a false start. Otherwise send
  `input_audio_buffer.commit` on each speech end, including the last one.
  The server starts recognition during capture but holds previews until
  `input_audio_buffer.committed` assigns the turn an `item_id`.
- Concatenate any `conversation.item.input_audio_transcription.delta` text
  for that item. Replace the preview with the single `transcript` in
  `conversation.item.input_audio_transcription.completed`, including when
  it is empty. Wait for the last completion before disconnecting. On error
  or disconnect, treat any pending text as incomplete.

### 本机听写与客户端断句

适用于客户端自行判断说话起止的场景。在终端 A 启动双遍服务，在另一个
终端按上方命令运行 `--dictation`。客户端使用表中的本机地址、模型名和
单独设置的本机密钥。仅支持直接连接的 WebSocket 听写，不提供文件上传。
KiroCrew 的测试基于候选分支的语音模块，请先确认所用版本包含该提供方。

同一条连接可以连续说多句话。客户端提交话轮后才显示预览，终稿会合并该话轮内
的多段识别结果。需要边说边显示时，请用上方的双遍字幕示例。

## Relay captions through New API

[New API](https://github.com/QuantumNous/new-api) can route a recording to a
local FunASR channel. The path is WAV client → New API `/v1/realtime` →
[new_api_realtime.py](new_api_realtime.py) → the Terminal A server.
Use the direct client above if you don't need gateway access controls.
Run all three servers on the same loopback interface, outside separate
container network namespaces. Keep both FunASR ports private.

**Use an isolated test instance with test credit.** In a local test of
New API v1.0.0-rc.53 the balance change exceeded the logged usage.
Avoid paid accounts on that release. Check user balance, token quota and
request logs together before enabling billing. With the same recording on
the [tested New API backend](https://github.com/QuantumNous/new-api/commit/06d1b71dee9c73b632ad6082d982b5d2cea1b4ab),
the balance change matched the logged usage.

1. Start Terminal A as above with the current Python server. The channel
   and WAV client need Python 3.11+ and `websockets` 15+.
2. In a new Bash terminal, choose a fresh channel secret. Enter it here
   and in the New API channel settings. Keep it separate from user tokens.

```sh
python -m pip install "websockets>=15"
read -rs -p 'Channel secret: ' FUNASR_RELAY_KEY && export FUNASR_RELAY_KEY
python FunASR/runtime/python/websocket/new_api_realtime.py --channel-port 21095 --funasr-port 10095
```

3. In New API, add an **OpenAI** channel. Set the base URL to
   `http://127.0.0.1:21095` (omit `/v1`), the channel key to that secret,
   and the model to `funasr-2pass`. Enable the channel in the user's group
   and configure pricing for this model under your gateway's policy.
   Use a dedicated test token with access to this model and available
   quota. A chat-completions channel test won't exercise this route.
4. From another terminal with the same environment, send the sample
   through New API. Use `--gateway-port` if it isn't listening on port 3000.

```sh
ffmpeg -i FunASR/runtime/funasr_api/asr_example.wav -ac 1 -ar 24000 -c:a pcm_s16le demo-24k.wav
read -rs -p 'New API user token: ' NEW_API_KEY && export NEW_API_KEY
python FunASR/runtime/python/websocket/new_api_realtime.py --wav demo-24k.wav
```

The example implements a transcription subset. Connect to
`/v1/realtime?model=funasr-2pass` using a Bearer header and no WebSocket
subprotocol. Wait for `session.created`. Send `input_audio_buffer.append`
text events with `audio` set to base64 mono 24 kHz PCM16LE. The sample
sends 360 ms per event in real time. Send `input_audio_buffer.commit` once.
Use one recording per connection, up to ten minutes, with no input pause
of 30 seconds or more. There is no chat, TTS, or session reconfiguration.

- Append `conversation.item.input_audio_transcription.delta` text to a
  draft keyed by `item_id`. On `conversation.item.input_audio_transcription.completed`,
  **replace** the draft with `transcript`, including an empty correction.
  Optional `funasr` metadata follows the same timestamp and speaker rules above.
- Wait for `funasr.transcription.done` after the final server acknowledgement.
  On `error` or closure without that event, mark the recording incomplete.
- Check the gateway's request log and quota after disconnection. Audio
  accounting depends on the gateway version, frame sizing and pricing.
  This example doesn't generate model token usage or a chat response.

The channel forwards no speaker enrollment requests. An all-zero recording returns zero
segments. That check doesn't detect quiet background noise.

### 通过 New API 中转实时字幕

以下步骤在同一台机器、同一个网络命名空间运行。只绑定回环地址。
先按上方 Terminal A 启动当前 Python 服务。渠道和客户端使用
Python 3.11+ 与 `websockets` 15+。先在独立测试实例使用测试额度。
实测 New API v1.0.0-rc.53 的消费记录与余额变动不符，请勿用该版本
接入付费账户。同一条样音在[测试过的后端版本](https://github.com/QuantumNous/new-api/commit/06d1b71dee9c73b632ad6082d982b5d2cea1b4ab)上两者一致。
启用计费前分别核对用户余额、令牌额度和消费记录。

1. 用单独的渠道密钥启动适配器。`--channel-port` 为渠道监听端口，
   `--funasr-port` 为 Terminal A 的服务端口。

```sh
python -m pip install "websockets>=15"
read -rs -p '请输入渠道密钥: ' FUNASR_RELAY_KEY && export FUNASR_RELAY_KEY
python FunASR/runtime/python/websocket/new_api_realtime.py --channel-port 21095 --funasr-port 10095
```

2. 在 New API 新建 **OpenAI** 渠道，填入上述渠道密钥，代理地址为
   `http://127.0.0.1:21095`，不加 `/v1`。模型名为 `funasr-2pass`。
   启用用户所在分组，按网关规则设置模型价格，准备有此模型访问权限和
   足够测试额度的用户令牌。聊天补全的测试按钮无法验证语音中转。
3. 在另一个终端使用用户令牌发送样音。`--gateway-port` 为 New API 端口。

```sh
ffmpeg -i FunASR/runtime/funasr_api/asr_example.wav -ac 1 -ar 24000 -c:a pcm_s16le demo-24k.wav
read -rs -p '请输入 New API 用户令牌: ' NEW_API_KEY && export NEW_API_KEY
python FunASR/runtime/python/websocket/new_api_realtime.py --gateway-port 3000 --wav demo-24k.wav
```

使用 Bearer 请求头连接 `/v1/realtime?model=funasr-2pass`，不传子协议。
收到 `session.created` 后以 `input_audio_buffer.append` 发送 base64 编码的
24 kHz 单声道 PCM16LE，样例每次发送 360 毫秒，最后发送一次
`input_audio_buffer.commit`。每次连接限一条不超过十分钟的录音，输入间隔
小于 30 秒。按 `item_id` 累加 `delta`，用 `completed` 的 `transcript`
覆盖对应的临时字幕，空结果也要覆盖。`funasr.transcription.done` 才代表
整段处理结束。全零录音返回零段，其他静音或背景噪声仍可能被识别成文字。

`funasr.timestamp` 等可选字段沿用原始分段时间基准。`spk_name` 和
`spk_score` 来自服务端已有的说话人注册库。适配器不负责注册或说话人
分离，`unknown` 可能包含多人。用量由网关统计，可能随帧长和价格策略变化。

Run the protocol tests without models from the checkout root.
从仓库根目录可以离线运行以下协议测试。

```sh
python tests/test_websocket_new_api_realtime.py -v
```

## Server options

The example works without a speaker database. The server skips the CAM++
download and returns `spk_name: "unknown"` and `spk_score: 0.0` for offline
segments. If you add a nonempty `speaker_db.json` next to the server script,
the first offline segment after the database refresh loads CAM++ for speaker
matching. Use `--speaker_db_reload_sec` to set the refresh interval.

### Use an enrolled speaker list

On a read-only installation, keep the reference file outside the checkout.
The server matches one enrolled label per offline segment. It cannot
separate overlapping voices or assign new labels to unknown speakers.

For a local CPU example, run the following in a private directory with a
consented reference recording named `guest.wav` (mono, 16 kHz). Use the
same CAM++ model for enrollment and serving. Set `SV_MODEL` to its local
directory for offline use. Otherwise the model ID below can download weights.

```sh
umask 077
export SV_MODEL="iic/speech_campplus_sv_zh-cn_16k-common"
python - <<'PYTHON'
import json
import os
from funasr import AutoModel

model = AutoModel(model=os.environ["SV_MODEL"], device="cpu", ngpu=0)
embedding = model.generate(input="guest.wav")[0]["spk_embedding"][0]
with open("voices.json", "x", encoding="utf-8") as out:
    json.dump({"guest": embedding.tolist()}, out)
PYTHON
```

Start the server from the same directory using the path to your checkout.

```sh
python /path/to/FunASR/runtime/python/websocket/funasr_wss_server.py \
  --host 127.0.0.1 --port 10095 --ngpu 0 --device cpu --certfile "" \
  --speaker_db "$PWD/voices.json" --sv_model "$SV_MODEL"
```

Check `spk_name` and `spk_score` in the offline response. With a matching
voice, expect `"spk_name": "guest"`. Keep the file private and outside
version control. All clients of this server share the same speaker list.
Use separate servers for unrelated groups. A match is unsuitable for authentication.

**中文说明**　用已获授权的 16 kHz 单声道录音生成参考文件。
只读部署可用 `--speaker_db` 指定代码目录外的私有文件，用 `--sv_model`
指定登记时使用的同一份本地 CAM++ 模型。离线结果的 `spk_name` 是匹配到的
标签，未匹配时为 `unknown`。每段最多匹配一人，无法拆分重叠语音或自动给
陌生人编号。同一服务的所有连接共享这份名单，不同用户组请分开部署。
参考文件请勿提交到仓库，匹配结果不能用于身份认证。

Run the following commands from `runtime/python/websocket` inside your checkout.

### Server arguments
```shell
python funasr_wss_server.py \
--port [port id] \
--asr_model [asr model_name] \
--asr_model_online [asr model_name] \
--punc_model [punc model_name] \
--ngpu [0 or 1] \
--ncpu [1 or 4] \
--certfile [path of certfile for ssl] \
--keyfile [path of keyfile for ssl]
```
### Local CPU server
```shell
python funasr_wss_server.py --host 127.0.0.1 --port 10095 --ngpu 0 --device cpu --certfile ""
```

## Client options

In a separate terminal, start at the root of your FunASR checkout. For the
file client, use an active Python environment and install its WebSocket
dependency (this may download a package; it does not download model weights):
```shell
cd runtime/python/websocket
python -m pip install websockets
```
Only the microphone examples below require PyAudio; for microphone input
install the additional client requirements from `requirements_client.txt`.

If you want infer from videos, you should install `ffmpeg`
```shell
apt-get install -y ffmpeg #ubuntu
# yum install -y ffmpeg # centos
# brew install ffmpeg # mac
# winget install ffmpeg # wins
pip3 install websockets ffmpeg-python
```

### Start client
#### API-reference
```shell
python funasr_wss_client.py \
--host [ip_address] \
--port [port id] \
--chunk_size ["5,10,5"=600ms, "8,8,4"=480ms] \
--chunk_interval [duration of send chunk_size/chunk_interval] \
--words_max_print [max number of words to print] \
--audio_in [single audio path or SCP manifest; omit for microphone input] \
--output_dir [if set, write the results to output_dir] \
--mode [`online` for streaming asr, `offline` for non-streaming, `2pass` for unifying streaming and non-streaming asr] \
--thread_num [thread_num for send data] \
--result_timeout [seconds to wait for the final server acknowledgement]
```

For the Python server, when `--audio_in` is set, the client sends `{"is_speaking": false, "is_end": true}` after the last audio frame. The server flushes pending online and offline inference before replying with `{"is_end": true, "is_final": true}`. If inference fails, the acknowledgement contains `{"is_end": true, "is_final": false, "error": "..."}`. The client waits up to `--result_timeout` seconds for this acknowledgement; the default is 300 seconds.

In file mode, check the command's exit status before consuming the results: it exits with status 1 if any file worker fails, including a rejected or missing final acknowledgement. With an SCP list, other workers may already have saved successful results. Inspect the failed worker's error before retrying individual files.

#### C++ two-pass server

Use `--mode cpp-2pass` for files sent to `funasr-wss-server-2pass`. The wire
mode stays `2pass`. The client keeps reading through sentence corrections
and exits on the matching final file reply, including an empty tail after
silence. The C++ server does not send another acknowledgement. For the
[source image](../../docs/SDK_advanced_guide_online.md#quick-start), run
from the repository root after the server starts.

```shell
python3 -m pip install websockets
python3 runtime/python/websocket/funasr_wss_client.py \
  --host 127.0.0.1 --port 10096 --ssl 0 --mode cpp-2pass \
  --audio_in runtime/funasr_api/asr_example.wav --result_timeout 60
```

Use the `2pass-offline` events for corrected text. The event log also
includes partial results. For the Python server or microphone input, keep
`--mode 2pass`.

#### C++ offline file server

Use `--mode cpp-offline` with `--audio_in` for the C++ `funasr-wss-server`.
Its one matching `offline` result completes the file, even when the text is empty
and `is_final` is false. See the [sample command](../../docs/websocket_protocol.md#python-client-for-the-c-file-server).
The Python server still requires its separate end acknowledgement in file mode.

#### Usage examples

**Send one WAV file.** Use a recording you have permission to send, in
16 kHz mono 16-bit PCM WAV format. From the client directory above, set
`WAV` to the actual file and `PORT` to the port of an already-running local
server. This example uses a non-TLS server on loopback; use `--ssl 1` for
the default TLS server. Only send audio to a server you trust.

```shell
WAV="./recordings/team meeting.wav"
PORT="${PORT:-10095}"
python funasr_wss_client.py --host 127.0.0.1 --port "$PORT" --ssl 0 \
  --mode offline --audio_in "$WAV" --output_dir ./results
```

A successful final acknowledgement lets the command exit with status 0.
For this single-file command, nonempty text replies are appended to
`./results/text.0_0`; an acknowledgement alone does not guarantee text.
Use a fresh results directory to avoid mixing runs. On failure, check stderr.

If the client reports `expected mono 16-bit PCM WAV`, create a separate
copy with FFmpeg. For example, from the same directory:

```shell
ffmpeg -nostdin -n -i "./recordings/team meeting.wav" -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le "./recordings/team meeting-mono.wav"
```

Set `WAV` to the new file and rerun the client command. `-n` prevents overwriting an existing file.

For a batch, pass a `.scp` file.
In each line put a recording ID, whitespace, then the full path, for example
`meeting01 ./recordings/team meeting.wav` (no shell quotes inside the list).
Relative audio paths are resolved from the client's working directory.

##### ASR offline client
Record from the microphone
```shell
# --chunk_interval, "10": 600/10=60ms, "5"=600/5=120ms, "20": 600/20=30ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode offline
```
Read a Kaldi-style wav.scp file
```shell
# --chunk_interval, "10": 600/10=60ms, "5"=600/5=120ms, "20": 600/20=30ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode offline --audio_in "./data/wav.scp" --output_dir "./results"
```

##### ASR streaming client
Record from the microphone
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode online --chunk_size "5,10,5"
```
Read a Kaldi-style wav.scp file
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode online --chunk_size "5,10,5" --audio_in "./data/wav.scp" --output_dir "./results"
```

##### ASR offline/online 2pass client
Record from the microphone
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode 2pass --chunk_size "8,8,4"
```
Read a Kaldi-style wav.scp file
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host 127.0.0.1 --port 10095 --ssl 0 --mode 2pass --chunk_size "8,8,4" --audio_in "./data/wav.scp" --output_dir "./results"
```

#### Python client API

Run `python -m pip install websocket-client` for this alternative client.
Here `data` is a chunk of mono 16 kHz signed 16-bit PCM bytes.

```python
from funasr_client_api import Funasr_websocket_recognizer
rcg=Funasr_websocket_recognizer(host="127.0.0.1",port="10095",is_ssl=False,mode="2pass")
# 2.send pcm data to asr engine and get asr result
text=rcg.feed_chunk(data)
print("text",text)
# 3.get last result, set timeout=3
text=rcg.close(timeout=3)
print("text",text)
```

## Acknowledge
1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We acknowledge [zhaoming](https://github.com/zhaomingwork/FunASR/tree/fix_bug_for_python_websocket) for contributing the websocket service.
3. We acknowledge [cgisky1980](https://github.com/cgisky1980/FunASR) for contributing the websocket service of offline model.
