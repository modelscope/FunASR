# 在 Dify 中用 FunASR 把语音转成文字

[English](README.md) · [安装 Dify 官方插件](https://marketplace.dify.ai/plugin/langgenius/funasr) · [下载 5.5 秒普通话样音](../../web-pages/product-site/assets/audio/speech-sample.wav)

Dify 的 **FunASR** 语音转文字插件会把录音发送给你部署的识别服务，并返回文字。下面用 CPU 运行 SenseVoice。已有服务可直接[连接 Dify](#连接-dify)。

## 用 CPU 启动 SenseVoice

在独立的 Python 环境里运行以下命令。已安装且可配合使用的 PyTorch 和 torchaudio 可以保留，直接从第二行开始。

```bash
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

首次启动会下载 SenseVoice 和语音活动检测模型。保留这个终端，服务只监听本机回环地址。

## 核对转写结果

打开[普通话样音](../../web-pages/product-site/assets/audio/speech-sample.wav)，在 GitHub 文件页选择 **Download raw file**。另开一个终端，进入下载目录后运行以下命令。

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@speech-sample.wav -F model=sensevoice
```

返回的 JSON 中，`text` 字段应包含**欢迎大家来体验达摩院推出的语音识别模型**。健康检查通过后仍需用音频验证转写。

## 连接 Dify

1. 在 Dify 工作空间安装 [langgenius 发布的 FunASR 插件](https://marketplace.dify.ai/plugin/langgenius/funasr)，进入**设置 → 模型供应商**，配置 **FunASR**。
2. 在**服务器地址**中填写插件可以访问的服务基础地址。仅当插件和服务共用网络命名空间时，才用 `http://127.0.0.1:8000/v1`。插件会自动追加 `/audio/transcriptions`。
3. 本机测试时 **API Key** 留空。网关要求鉴权时使用网关密钥。将语音转文字模型设为 `sensevoice`，在应用中启用语音输入。
4. 用一段不含敏感信息的短录音核对应用中的文字。预设模型的单文件上限为 25 MB，Dify 或网关还可能设置更低的限制。

**使用 Docker 时**，容器内的回环地址指向该容器自身。如果服务单独部署在同一私有网络并监听可达地址，服务名为 `funasr`，可填写 `http://funasr:8000/v1`。上面的本机命令无法供独立容器访问。跨网络访问前请配置 [TLS、鉴权和上传限制](../openai_api/SECURITY_zh.md)，并确认 Dify 和后续工具如何保存或转发文字。

## 其他用法

- **切换模型。** 服务和 Dify 预设应一致。发布版服务还支持 `paraformer` 和 `fun-asr-nano`，模型和设备要求见[服务指南](../../docs/agent_integration_zh.md#http-服务)。转写英文时，先检查服务的 `/v1/models` 列表。若有 `paraformer-en`，可在 Dify 中直接选择它。旧版安装包缺少该预设时，可使用[示例服务](../openai_api/README_zh.md#api-contract)。
- **在工作流中上传文件。** 如需读取 `segments` 等 JSON 字段，可用 [multipart HTTP 节点](../openai_api/WORKFLOWS_zh.md#dify-自定义工具或-http-节点)。[语音转文字插件](https://github.com/langgenius/dify-official-plugins/tree/main/models/funasr)返回转写文本，时间戳和说话人信息的可用性取决于模型与请求参数。

[FunASR 仓库](https://github.com/modelscope/FunASR) · [Dify 仓库](https://github.com/langgenius/dify) · [FunASR 官网](https://www.funasr.com)
