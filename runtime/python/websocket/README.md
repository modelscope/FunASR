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

## Server options

The example works without a speaker database. The server skips the CAM++
download and returns `spk_name: "unknown"` and `spk_score: 0.0` for offline
segments. If you add a nonempty `speaker_db.json` next to the server script,
the first offline segment after the database refresh loads CAM++ for speaker
matching. Use `--speaker_db_reload_sec` to set the refresh interval.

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
