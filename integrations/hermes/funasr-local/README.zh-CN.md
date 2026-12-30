# 用本机 FunASR 转写 Hermes Agent 语音消息

[English](README.md)

给 Hermes 发一条语音，或按住说话后松开，`funasr` 转写插件就会把整段录音交给同一台机器上的 FunASR 服务。模型常驻内存，连续发消息无需重复加载。无需语音 API 密钥。录音结束后返回文字，不提供实时字幕。

## 1. 启动语音服务

先安装 FFmpeg。建议给语音服务单独准备 Python 环境，避免 PyTorch 依赖影响 Hermes。已有匹配的 PyTorch 和 torchaudio 时可跳过第一行。

```sh
python -m pip install torch torchaudio
python -m pip install -U funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

保留该进程。服务首次运行可能联网下载模型。另开终端执行 `curl http://127.0.0.1:8000/health`，等待 `status` 变为 `ok` 并查看 `models_loaded` 列表。若 Hermes 运行在容器中，服务需要与它共享网络命名空间。

## 2. 启用插件并选择转写服务

在当前 Hermes Agent 配置环境中执行以下命令。需要 Hermes Agent 1.1.2 或更新版本。启用第三方插件前请先阅读源码。

```sh
hermes plugins install 'modelscope/FunASR#integrations/hermes/funasr-local' --enable
```

如果已有 FunASR 源码，也可以从本地安装。首次安装到默认配置时，在 FunASR 仓库根目录执行以下命令。使用其他配置时，先将 `HERMES_HOME` 指向对应目录。

```sh
plugins="${HERMES_HOME:-$HOME/.hermes}/plugins"
mkdir -p "$plugins"
test ! -e "$plugins/funasr-local" && cp -R integrations/hermes/funasr-local "$plugins/"
```

手动安装时，需将 `funasr-local` 追加到该配置 `config.yaml` 已有的 `plugins.enabled` 列表，保留其他插件。

```yaml
plugins:
  enabled:
    - funasr-local
```

如更换端口，运行 `hermes plugins config funasr-local`，将 `port` 设成与服务端相同的整数。将下面的字段合并到当前配置的 `config.yaml`。如果已有 `stt.use_gateway: true` 或 `stt.providers.funasr` 命令配置，请先移除，以免它们优先接管转写。

```yaml
stt:
  enabled: true
  provider: funasr
  streaming: false
  funasr:
    model: sensevoice
    language: auto
voice:
  streaming_stt: "off"
```

重启网关或命令行，试发一条短语音。找不到提供方时，在当前配置下运行 `hermes plugins enable funasr-local` 并重启。模型列表在服务停止时也能显示，连接失败时请查看服务端终端和端口。

- 粤语录音可设为 `language: yue`，多语言录音建议保留 `auto`。SenseVoice 还支持 `zh`、`en`、`ja`、`ko`。使用 SenseVoice 时，插件将 `zh-HK` 映射为 `yue`。
- 还可选择 `fun-asr-nano`、`fun-asr-mlt-nano` 或 `paraformer`。请同时调整服务端的 `--model` 和配置中的 `model`。不同模型支持的语言有差异，`auto` 会省略语言提示。
- 恢复原来的语音设置后，可执行 `hermes plugins disable funasr-local` 停用插件。服务进程需要单独停止。

## 数据流向

插件先检查 Hermes 对所选录音的读取权限，再请求 `GET /health`，随后通过 `POST /v1/audio/transcriptions` 提交使用通用文件名的音频、模型名、JSON 输出格式和可选的语言提示。两个请求都只发往 `http://127.0.0.1` 的指定端口，不使用环境代理，不跟随重定向。健康检查只能确认响应格式，请确保端口由可信的本机服务使用。

插件不执行 shell 命令、不启动后台进程、不保存凭据、不发送遥测数据，也不会自行更新。单独启动的语音服务可能使用临时文件并缓存下载的模型。Hermes 可能将转写结果发给所配置的语言模型。

## 验证范围

在 Linux CPU 上使用 Hermes Agent 1.1.2、FunASR 1.5.0 和 SenseVoiceSmall 实测。经过 Hermes 转写入口的 7 组结果均与直连服务一致，覆盖粤语、普通话、英语和静音，涉及 WAV、OGG、M4A 和 WebM。其中一条 WebM 录音两条路径均误识一个字。其他模型及外部聊天账号尚未实测。可在 FunASR 仓库根目录用 Hermes 的 Python 环境执行 `python integrations/hermes/tests/test_local.py` 进行离线协议测试。
