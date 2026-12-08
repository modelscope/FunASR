# Service with websocket-python

This is a demo using funasr pipeline with websocket python-api. It supports the offline, online, offline/online-2pass unifying speech recognition. 

## For the Server

### Install the modelscope and funasr

```shell
pip install -U modelscope funasr
# For the users in China, you could install with the command:
# pip install -U modelscope funasr -i https://mirror.sjtu.edu.cn/pypi/web/simple
git clone https://github.com/modelscope/FunASR.git && cd FunASR
```

### Install the requirements for server

```shell
cd runtime/python/websocket
pip install -r requirements_server.txt
```

### Start server

##### API-reference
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
##### Usage examples
```shell
python funasr_wss_server.py --port 10095
```

## For the client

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

When `--audio_in` is set, the client sends `{"is_speaking": false, "is_end": true}` after the last audio frame. The server flushes pending online and offline inference before replying with `{"is_end": true, "is_final": true}`. If inference fails, the acknowledgement contains `{"is_end": true, "is_final": false, "error": "..."}`. The client waits up to `--result_timeout` seconds for this acknowledgement; the default is 300 seconds.

In file mode, check the command's exit status before consuming the results: it exits with status 1 if any file worker fails, including a rejected or missing final acknowledgement. With an SCP list, other workers may already have saved successful results. Inspect the failed worker's error before retrying individual files.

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
Recording from mircrophone
```shell
# --chunk_interval, "10": 600/10=60ms, "5"=600/5=120ms, "20": 600/12=30ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode offline
```
Loadding from wav.scp(kaldi style)
```shell
# --chunk_interval, "10": 600/10=60ms, "5"=600/5=120ms, "20": 600/12=30ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode offline --audio_in "./data/wav.scp" --output_dir "./results"
```

##### ASR streaming client
Recording from mircrophone
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode online --chunk_size "5,10,5"
```
Loadding from wav.scp(kaldi style)
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode online --chunk_size "5,10,5" --audio_in "./data/wav.scp" --output_dir "./results"
```

##### ASR offline/online 2pass client
Recording from mircrophone
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode 2pass --chunk_size "8,8,4"
```
Loadding from wav.scp(kaldi style)
```shell
# --chunk_size, "5,10,5"=600ms, "8,8,4"=480ms
python funasr_wss_client.py --host "0.0.0.0" --port 10095 --mode 2pass --chunk_size "8,8,4" --audio_in "./data/wav.scp" --output_dir "./results"
```

#### Websocket api
```shell
# class Funasr_websocket_recognizer example with 3 step
# 1.create an recognizer 
rcg=Funasr_websocket_recognizer(host="127.0.0.1",port="30035",is_ssl=True,mode="2pass")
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
