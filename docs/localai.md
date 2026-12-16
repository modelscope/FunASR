# Transcribe with SenseVoice in LocalAI

[中文](localai_zh.md) · [Deployment options](deployment_matrix.md)

If the model appears in `/v1/models` but your first transcription stalls, prepare both checkpoints before starting the server. The [LocalAI v5.2.0 FunASR backend](https://github.com/mudler/LocalAI/blob/v5.2.0/backend/python/funasr/backend.py) always loads a separate voice activity detector (`fsmn-vad`). A warm cache alone can still trigger a lookup when the backend requests a model by ID.

This example runs the [LocalAI v5.2.0 Linux binary](https://github.com/mudler/LocalAI/releases/tag/v5.2.0) and its external Python backend on the same host. They share audio files by path. Keep both ports on a trusted loopback interface. The API key protects HTTP only.

## Prepare the two models

Use a fresh working directory and Bash. Start all three terminals there. In terminal 1 activate the backend Python environment and set `BACKEND` to the absolute path of [LocalAI's FunASR backend directory](https://github.com/mudler/LocalAI/tree/v5.2.0/backend/python/funasr). It must already contain `backend.py`, `backend_pb2.py` and `backend_pb2_grpc.py`. Use a matching LocalAI checkout and its backend installation instructions. Keep FFmpeg on your path.

Run this once with network access. The snapshots used here totaled about 944 MB. Keep the same cache location and user for subsequent starts. For an existing cache, retain your current `MODELSCOPE_CACHE` instead of setting a new one.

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

The examples use the backend's default `master` revision. A cached branch can be stale. Record and verify the model revisions and file hashes before moving a deployment offline.

## Start one backend in terminal 1

**Current FunASR source with cache-only loading.** The backend environment must contain this [loader](../funasr/download/download_model_from_hub.py). This option applies to the generic ModelScope loader, including the VAD alias. [Python API details](python_api.md#reproducibility-and-offline-use).

```bash
export FUNASR_MODELSCOPE_LOCAL_ONLY=1
python "$BACKEND/backend.py" --addr 127.0.0.1:50051
```

**FunASR 1.4.29.** This release ignores the variable above. Create the two directory links once in a private directory. FunASR resolves the two model IDs relative to the backend's working directory. On later starts run just the last line. Keep the link targets available.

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

## Start the HTTP server in terminal 2

Set the same private `LOCALAI_API_KEY` in terminals 2 and 3 before starting. Put the Linux executable on your path as `local-ai`. The client uses the YAML name and the backend receives the ModelScope ID.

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

## Check actual speech in terminal 3

A successful model listing only confirms registration. Send both sample clips and reject empty text even on HTTP 200.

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

Look for an English sentence about a tribal chieftain and a Chinese sentence mentioning `早上九点`. Exact wording may vary. If the request fails, check terminal 1 for a missing VAD snapshot, a different cache directory, or an unreadable audio path. A backend exception can also yield an empty transcript. This example checks transcription only. The backend sets segment start and end times to zero.
