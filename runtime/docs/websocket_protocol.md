([简体中文](./websocket_protocol_zh.md)|English)

# WebSocket/gRPC Communication Protocol
This protocol is the communication protocol for the FunASR software package, which includes offline file transcription ([deployment document](./SDK_tutorial.md)) and real-time speech recognition ([deployment document](./SDK_tutorial_online.md)).

## Offline File Transcription

### Python client for the C++ file server

Start the [C++ file server](./SDK_advanced_guide_offline.md) first. For a local server using plain WebSocket on port 10095, run this from the repository root.

```shell
python -m pip install websockets
python runtime/python/websocket/funasr_wss_client.py --host 127.0.0.1 --port 10095 \
  --ssl 0 --mode cpp-offline --audio_in runtime/funasr_api/asr_example.wav \
  --result_timeout 60
```

`cpp-offline` is a client option. The wire mode stays `offline`. After `is_speaking: false`, `funasr-wss-server` returns one result with the same `wav_name`. Silence can produce empty text. Finish on that result. For the [Python server](../python/websocket/README.md), use `--mode offline` to wait for its separate end acknowledgement.

### Sending Data from Client to Server
#### Message Format
Configuration parameters and meta information are in JSON format, while audio data is in bytes.
#### Initial Communication
The message (which needs to be serialized in JSON) is:
```json
{
  "mode": "offline",
  "wav_name": "wav_name",
  "is_speaking": true,
  "wav_format": "pcm",
  "audio_fs": 16000,
  "chunk_size": [5, 10, 5],
  "hotwords": "{\"阿里巴巴\":20,\"通义实验室\":30}",
  "itn": true
}
```
Parameter explanation:
```text
`mode`: `offline`, indicating the inference mode for offline file transcription
`wav_name`: the name of the audio file to be transcribed
`wav_format`: the audio and video file extension, such as pcm, mp3, mp4, etc.
`is_speaking`: false indicates the end of a sentence, such as a VAD segmentation point or the end of a WAV file
`audio_fs`: when the input audio is in PCM format, the audio sampling rate parameter needs to be added
`hotwords`: a JSON string mapping hotwords to weights, as shown above.
`itn`: send the JSON boolean true to enable inverse text normalization or false to disable it.
```

When sending an MP3 file to the Python WebSocket server, set `"wav_format": "mp3"`. On `main`, a new connection defaults to signed 16-bit little-endian PCM if `wav_format` is omitted. The [v1.5.0 Python server](https://github.com/modelscope/FunASR/blob/v1.5.0/runtime/python/websocket/funasr_wss_server.py) does not pass this setting to the model.

The Python client sends `"itn": true` by default (`--use_itn 1`). Use `--use_itn 0` to disable inverse text normalization, for example to request spoken numbers such as “fifty” instead of “50”. The Python WebSocket server forwards a JSON boolean as `use_itn` to both streaming and offline ASR. Omitting `itn` on a new connection keeps the model default. The effect depends on the model.

#### Sending Audio Data
For PCM format, directly send the audio data. For other audio formats, send the header information and audio and video bytes data together. Multiple sampling rates and audio and video formats are supported.

#### Sending End of Audio Flag
After sending the audio data, an end-of-audio flag needs to be sent (which needs to be serialized in JSON):
```json
{"is_speaking": false}
```

### Sending Data from Server to Client
#### Sending Recognition Results
The message (serialized in JSON) is:
```json
{"mode": "offline", "wav_name": "wav_name", "text": "asr output", "is_final": false, "timestamp":"[[100,200], [200,500]]", "stamp_sents":[]}
```
Parameter explanation:
```text
`mode`: `offline`, indicating the inference mode for offline file transcription
`wav_name`: the name of the audio file to be transcribed
`text`: the text output of speech recognition
`is_final`: false in the single C++ file reply. The reply completes this file.
`timestamp`：If AM is a timestamp model, it will return this field, indicating the timestamp, in the format of "[[100,200], [200,500]]"
`stamp_sents`：If AM is a timestamp model, it will return this field, indicating the stamp_sents, in the format of [{"text_seg":"正 是 因 为","punc":",","start":430,"end":1130,"ts_list":[[430,670],[670,810],[810,1030],[1030,1130]]}]
```

## Real-time Speech Recognition

### Test the C++ two-pass server with the Python client

Start the [source image](SDK_advanced_guide_online.md#quick-start). Open another terminal at the FunASR repository root on the same machine. The source example uses local port 10096. For the [deployment script](SDK_tutorial_online.md) with its default settings, use `--port 10095 --ssl 1`.

```shell
python3 -m pip install websockets
python3 runtime/python/websocket/funasr_wss_client.py \
  --host 127.0.0.1 --port 10096 --ssl 0 --mode cpp-2pass \
  --audio_in runtime/funasr_api/asr_example.wav --result_timeout 60
```

Look for `2pass-online` partial text, then check that the `2pass-offline` correction contains “语音识别模型”. The client should exit successfully.

The wire mode is `2pass`. A `2pass-offline` correction can end a sentence while audio is still streaming. After sending all frames and `is_speaking: false`, wait for `is_final: true` with the same `wav_name`. With trailing silence, the final reply can have empty text and no `mode`. The C++ server sends no separate `is_end` acknowledgement.

For the [Python server](../python/websocket/README.md), use `--mode 2pass`. Its separate `is_end: true` message must also have `is_final: true` for success.

### System Architecture Diagram

<div align="left"><img src="images/2pass.jpg" width="600" alt="Two-pass WebSocket transcription flow"/></div>

### Sending Data from Client to Server
#### Message Format
Configuration parameters and meta information are in JSON format, while audio data is in bytes.

#### Initial Communication
The message (which needs to be serialized in JSON) is:
```json
{
  "mode": "2pass",
  "wav_name": "wav_name",
  "is_speaking": true,
  "wav_format": "pcm",
  "audio_fs": 16000,
  "chunk_size": [5, 10, 5],
  "hotwords": "{\"阿里巴巴\":20,\"通义实验室\":30}",
  "itn": true
}
```
Parameter explanation:
```text
`mode`: `offline` indicates the inference mode for single-sentence recognition; `online` indicates the inference mode for real-time speech recognition; `2pass` indicates real-time speech recognition and offline model correction for sentence endings.
`wav_name`: the name of the audio file to be transcribed
`wav_format`: the audio and video file extension, such as pcm, mp3, mp4, etc. (Note: only PCM audio streams are supported in version 1.0)
`is_speaking`: false indicates the end of a sentence, such as a VAD segmentation point or the end of a WAV file
`chunk_size`: indicates the latency configuration of the streaming model, `[5,10,5]` indicates that the current audio is 600ms long, with a 300ms look-ahead and look-back time.
`audio_fs`: when the input audio is in PCM format, the audio sampling rate parameter needs to be added
`hotwords`: a JSON string mapping hotwords to weights, as shown above.
`itn`: send the JSON boolean true to enable inverse text normalization or false to disable it.
```
#### Sending Audio Data
Directly send the audio data, removing the header information and sending only the bytes data. Supported audio sampling rates are 8000 (which needs to be specified as audio_fs in message), and 16000.
#### Sending End of Audio Flag
After sending the audio data, an end-of-audio flag needs to be sent (which needs to be serialized in JSON):
```json
{"is_speaking": false}
```
### Sending Data from Server to Client
#### Sending Recognition Results
The message (serialized in JSON) is:

```json
{"mode": "2pass-online", "wav_name": "wav_name", "text": "asr output", "is_final": true, "timestamp":"[[100,200], [200,500]]", "stamp_sents":[]}
```
Parameter explanation:
```text
`mode`: indicates the inference mode, divided into `2pass-online` for real-time recognition results and `2pass-offline` for 2-pass corrected recognition results.
`wav_name`: the name of the audio file to be transcribed
`text`: the text output of speech recognition. Join `2pass-online` texts as they are: the Python server starts one with a space if it begins with a new English word
`is_final`: indicating the end of recognition
`timestamp`：If AM is a timestamp model, it will return this field, indicating the timestamp, in the format of "[[100,200], [200,500]]"
`stamp_sents`：If AM is a timestamp model, it will return this field, indicating the stamp_sents, in the format of [{"text_seg":"正 是 因 为","punc":",","start":430,"end":1130,"ts_list":[[430,670],[670,810],[810,1030],[1030,1130]]}]
```
