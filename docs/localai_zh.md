# 通过 LocalAI 用 SenseVoice 转写音频

[English](localai.md) · [部署方式](deployment_matrix_zh.md)

如果 `/v1/models` 已经列出模型，首次转写却一直等待，请在启动服务前备齐两个模型。[LocalAI v5.2.0 的 FunASR 后端](https://github.com/mudler/LocalAI/blob/v5.2.0/backend/python/funasr/backend.py) 还会加载独立的语音活动检测模型 `fsmn-vad`。即使已有缓存，后端按模型名启动时仍可能访问远端。

本例在同一台 Linux 主机上运行 [LocalAI v5.2.0](https://github.com/mudler/LocalAI/releases/tag/v5.2.0) 和外部 Python 后端。两个进程通过文件路径共享音频。请在可信主机上仅监听本地回环地址，API 密钥只保护 HTTP 接口。

## 准备两个模型

新建一个工作目录，在这个目录里打开三个 Bash 终端。在终端 1 激活后端 Python 环境，将 `BACKEND` 设为 [LocalAI 的 FunASR 后端目录](https://github.com/mudler/LocalAI/tree/v5.2.0/backend/python/funasr)的绝对路径。请先按对应版本的后端安装说明准备好 `backend.py`、`backend_pb2.py` 和 `backend_pb2_grpc.py`，并确认能从命令行运行 FFmpeg。

联网运行一次以下命令。实测两个快照合计约 944 MB。后续启动请使用相同的用户和缓存目录。复用已有缓存时保留原来的 `MODELSCOPE_CACHE`，跳过第一行设置。

```bash
export MODELSCOPE_CACHE="$PWD/ms-cache"
python - <<'PY'
from pathlib import Path
from shutil import copyfile
from modelscope import snapshot_download

for name in ("iic/SenseVoiceSmall", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"):
    path = Path(snapshot_download(name, revision="master")).resolve()
    for filename in ("configuration.json", "config.yaml", "model.pt"):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    print(name, path)
    if name == "iic/SenseVoiceSmall":
        for lang in ("en", "zh"):
            copyfile(path / "example" / f"{lang}.mp3", f"{lang}.mp3")
PY
```

这里使用后端默认的 `master` 分支，离线缓存可能落后于远端。离线部署前请记录并核对模型版本和文件摘要。

## 在终端 1 选择一种方式启动后端

**支持仅缓存模式的 FunASR 源码版**。请确认后端 Python 环境使用了这版[加载器](../funasr/download/download_model_from_hub.py)。这个选项对通用 ModelScope 加载器生效，也覆盖 VAD 别名。详见 [Python API](python_api_zh.md)。

```bash
export FUNASR_MODELSCOPE_LOCAL_ONLY=1
python "$BACKEND/backend.py" --addr 127.0.0.1:50051
```

**FunASR 1.4.29**。这个版本会忽略上面的变量。请在私有目录中为两个快照各创建一个目录链接，让 FunASR 按后端工作目录中的相对路径解析模型名。以后只需执行最后一行，并保持链接目标可用。

```bash
python - <<'PY'
from pathlib import Path
from modelscope import snapshot_download

root = Path("backend-models")
root.mkdir(mode=0o700)
for name in ("iic/SenseVoiceSmall", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"):
    target = Path(snapshot_download(name, revision="master", local_files_only=True))
    link = root / name
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(target.resolve(strict=True), target_is_directory=True)
PY
(cd backend-models && python "$BACKEND/backend.py" --addr 127.0.0.1:50051)
```

## 在终端 2 启动 HTTP 服务

启动前，在终端 2 和终端 3 中设置相同的私有 `LOCALAI_API_KEY`。请确保 Linux 可执行文件能以 `local-ai` 命令运行。客户端使用 YAML 的服务名，后端收到的是 ModelScope 模型 ID。

```bash
mkdir -p models
cat > models/funasr.yaml <<'YAML'
name: funasr-sensevoice
backend: funasr
parameters:
  model: iic/SenseVoiceSmall
known_usecases:
  - transcript
YAML
local-ai run --address 127.0.0.1:8080 --models-path ./models \
  --external-grpc-backends funasr:127.0.0.1:50051 \
  --disable-backend-install --autoload-galleries=false --autoload-backend-galleries=false
```

## 在终端 3 检查真实转写

模型列表只能确认注册成功。发送两段语音，即使 HTTP 返回 200，也要检查转写文本是否为空。

```bash
set -eo pipefail
for lang in en zh; do
  curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
    -H "Authorization: Bearer ${LOCALAI_API_KEY:?}" \
    -F model=funasr-sensevoice -F language="$lang" -F file=@"$lang.mp3" |
  python -c 'import json, sys
text = json.load(sys.stdin)["text"].strip()
if not text:
    sys.exit("Empty transcript. Check the backend log.")
print(text)'
done
```

英文应提到部落首领，中文应包含“早上九点”，具体用词可能有差异。若请求失败，请先看终端 1 的日志，检查是否缺少 VAD 快照、缓存目录是否一致、后端能否读到音频。后端遇到异常时也可能返回空文本。本例只检查转写，后端返回的片段起止时间均为零。
