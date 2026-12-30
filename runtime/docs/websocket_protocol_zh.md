(简体中文|[English](./websocket_protocol.md))
# websocket/grpc通信协议

本协议为FunASR软件包通信协议，分为离线文件转写（[部署文档](./SDK_tutorial_zh.md)），实时语音识别（[部署文档](./SDK_tutorial_online_zh.md)）

## 离线文件转写

### 用 Python 连接 C++ 文件服务

先启动 [C++ 离线文件服务](./SDK_advanced_guide_offline_zh.md)。如果服务在本机 10095 端口使用明文 WebSocket，从仓库根目录发送示例录音。

```shell
python -m pip install websockets
python runtime/python/websocket/funasr_wss_client.py --host 127.0.0.1 --port 10095 \
  --ssl 0 --mode cpp-offline --audio_in runtime/funasr_api/asr_example.wav \
  --result_timeout 60
```

`cpp-offline` 是客户端选项，发给服务端的 `mode` 仍是 `offline`。发送 `is_speaking: false` 后，`funasr-wss-server` 返回一条同名结果，静音时文字可以为空。收到结果即可结束，无需等待第二条消息。连接 [Python 服务](../python/websocket/README.md) 时请用 `--mode offline`，它会另发结束确认。

### 从客户端往服务端发送数据
#### 消息格式
配置参数与meta信息用json，音频数据采用bytes
#### 首次通信
message为（需要用json序列化）：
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
参数介绍：
```text
`mode`：`offline`，表示推理模式为离线文件转写
`wav_name`：表示需要推理音频文件名
`wav_format`：表示音视频文件后缀名，可选pcm、mp3、mp4等
`is_speaking`：false 表示断句尾点，例如，vad切割点，或者一条wav结束
`audio_fs`：当输入音频为pcm数据时，需要加上音频采样率参数
`hotwords`：热词及权重组成的 JSON 字符串，格式见上方示例。
`itn`：使用 JSON 布尔值 true 开启逆文本归一化，false 关闭。
`svs_lang`: C++ 运行时的 SenseVoiceSmall 语种设置，默认为“auto”。
`svs_itn`: C++ 运行时的 SenseVoiceSmall 标点与 ITN 开关，默认为 true。Python WebSocket 服务使用上面的 `itn`。
```

向 Python WebSocket 服务发送 MP3 文件时，请设置 `"wav_format": "mp3"`。在 `main` 分支上，新连接省略 `wav_format` 时按 16 位小端有符号 PCM 读取。[v1.5.0 的 Python 服务](https://github.com/modelscope/FunASR/blob/v1.5.0/runtime/python/websocket/funasr_wss_server.py) 不会把这个设置传给模型。

Python 客户端默认发送 `"itn": true`（`--use_itn 1`）。使用 `--use_itn 0` 关闭逆文本归一化，例如在支持该选项的模型上保留口语形式的数字。Python WebSocket 服务端将布尔值作为 `use_itn` 传给实时和离线识别模型。新连接省略 `itn` 时沿用模型默认设置。实际输出取决于模型。

注：热词权重仅在fst热词服务下生效。

#### 发送音频数据
pcm直接将音频数据，其他格式音频数据，连同头部信息与音视频bytes数据发送，支持多种采样率与音视频格式

#### 发送音频结束标志
音频数据发送结束后，需要发送结束标志（需要用json序列化）：
```json
{"is_speaking": false}
```

### 从服务端往客户端发数据
#### 发送识别结果
message为（采用json序列化）
```json
{"mode": "offline", "wav_name": "wav_name", "text": "asr output", "is_final": false,"timestamp":"[[100,200], [200,500]]","stamp_sents":[]}
```
参数介绍：
```text
`mode`：`offline`，表示推理模式为离线文件转写
`wav_name`：表示需要推理音频文件名
`text`：表示语音识别输出文本
`is_final`：C++ 离线文件服务的单条结果为 false，收到即表示处理完该文件。
`timestamp`：如果AM为时间戳模型，会返回此字段，表示时间戳，格式为 "[[100,200], [200,500]]"(ms)
`stamp_sents`：如果AM为时间戳模型，会返回此字段，表示句子级别时间戳，格式为 [{"text_seg":"正 是 因 为","punc":",","start":430,"end":1130,"ts_list":[[430,670],[670,810],[810,1030],[1030,1130]]}]
```

## 实时语音识别

### 用 Python 客户端测试 C++ 双遍服务

先按[源码镜像指南](SDK_advanced_guide_online_zh.md#快速上手)启动服务。另开终端，在同一台机器的 FunASR 仓库根目录运行下面的命令。源码示例使用本机端口 10096。如果使用[一键部署脚本](SDK_tutorial_online_zh.md)的默认配置，改用 `--port 10095 --ssl 1`。

```shell
python3 -m pip install websockets
python3 runtime/python/websocket/funasr_wss_client.py \
  --host 127.0.0.1 --port 10096 --ssl 0 --mode cpp-2pass \
  --audio_in runtime/funasr_api/asr_example.wav --result_timeout 60
```

先看 `2pass-online` 的实时文字，再核对 `2pass-offline` 的修正结果中是否包含“语音识别模型”。客户端应正常退出。

客户端仍发送 `mode: "2pass"`。中间的 `2pass-offline` 只修正一句话。发送完音频和 `is_speaking: false` 后，等待同一 `wav_name` 的 `is_final: true`。如果录音结尾是静音，最后一条消息可以是空文本且没有 `mode`。C++ 服务不会再单独发 `is_end`。

连接 [Python 服务](../python/websocket/README.md) 时使用 `--mode 2pass`。该服务另发 `is_end: true`，只有同时收到 `is_final: true` 才表示文件处理成功。

### 系统架构图

<div align="left"><img src="images/2pass.jpg" width="600" alt="双遍 WebSocket 转写流程"/></div>

### 从客户端往服务端发送数据
#### 消息格式
配置参数与meta信息用json，音频数据采用bytes

#### 首次通信
message为（需要用json序列化）：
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
参数介绍：
```text
`mode`：`offline`，表示推理模式为一句话识别；`online`，表示推理模式为实时语音识别；`2pass`：表示为实时语音识别，并且说话句尾采用离线模型进行纠错。
`wav_name`：表示需要推理音频文件名
`wav_format`：表示音视频文件后缀名，只支持pcm音频流
`is_speaking`：表示断句尾点，例如，vad切割点，或者一条wav结束
`chunk_size`：表示流式模型latency配置，`[5,10,5]`，表示当前音频为600ms，并且回看300ms，又看300ms。
`audio_fs`：当输入音频为pcm数据是，需要加上音频采样率参数
`hotwords`：热词及权重组成的 JSON 字符串，格式见上方示例。
`itn`：使用 JSON 布尔值 true 开启逆文本归一化，false 关闭。
`svs_lang`: C++ 运行时的 SenseVoiceSmall 语种设置，默认为“auto”。
`svs_itn`: C++ 运行时的 SenseVoiceSmall 标点与 ITN 开关，默认为 true。Python WebSocket 服务使用上面的 `itn`。
```
注：热词权重仅在fst热词服务下生效。

#### 发送音频数据
直接将音频数据，移除头部信息后的bytes数据发送，支持音频采样率为8000（`message`中需要指定`audio_fs`为8000），16000
#### 发送结束标志
音频数据发送结束后，需要发送结束标志（需要用json序列化）：
```json
{"is_speaking": false}
```
### 从服务端往客户端发数据
#### 发送识别结果
message为（采用json序列化）
```json
{"mode": "2pass-online", "wav_name": "wav_name", "text": "asr output", "is_final": true, "timestamp":"[[100,200], [200,500]]","stamp_sents":[]}
```
参数介绍：
```text
`mode`：表示推理模式，分为`2pass-online`，表示实时识别结果；`2pass-offline`，表示2遍修正识别结果
`wav_name`：表示需要推理音频文件名
`text`：表示语音识别输出文本。`2pass-online` 的文本请原样拼接：以新英文单词开头时，Python 服务端会在开头带上空格
`is_final`：表示识别结束
`timestamp`：如果AM为时间戳模型，会返回此字段，表示时间戳，格式为 "[[100,200], [200,500]]"(ms)
`stamp_sents`：如果AM为时间戳模型，会返回此字段，表示句子级别时间戳，格式为 [{"text_seg":"正 是 因 为","punc":",","start":430,"end":1130,"ts_list":[[430,670],[670,810],[810,1030],[1030,1130]]}]
```
