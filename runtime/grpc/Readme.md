# Serve Paraformer over gRPC

Run the C++ CPU server and transcribe a sample WAV from Python. The client tries
offline, online and two-pass recognition in sequence. The server listens on
all interfaces without authentication or TLS. Run this example on an isolated
network and keep the port private.

## 1. Build the server

Start at the repository root. On Ubuntu 24.04, install the development
packages, including both the protobuf compiler and the gRPC C++ plugin.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libgrpc++-dev libprotobuf-dev \
  protobuf-compiler protobuf-compiler-grpc nlohmann-json3-dev
cd runtime/grpc
```

Extract the [ONNX Runtime CPU archive for your platform](https://github.com/microsoft/onnxruntime/releases).
Set the path to the directory containing `include/onnxruntime_cxx_api.h`
and `lib/libonnxruntime.so`. A Python wheel alone does not supply the C++ headers.

```bash
export ONNXRUNTIME_DIR=/absolute/path/to/extracted/onnxruntime
bash build.sh
./build/bin/paraformer-server --help
```

The build compiles the shared FunASR runtime and generates the C++ protocol
files. PCM input needs no FFmpeg build. The script reuses the build directory.
To switch toolchains, choose a fresh directory with `BUILD_DIR` and update
the executable path below. With multiple gRPC installations, pass
`-DgRPC_DIR=/path/to/cmake/grpc` to `bash build.sh` to select a matching
toolchain. Use `CMAKE_BUILD_PARALLEL_LEVEL=2` to reduce build memory use.

## 2. Get the four quantized ONNX models

Stay in `runtime/grpc`. Skip the download if you already have the four model
directories below. Each contains `model_quant.onnx` and its configuration.
The online recognizer also needs `decoder_quant.onnx`.

```bash
python -m pip install -U modelscope
python - <<'PY'
from modelscope import snapshot_download

models = {
    "offline": "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx",
    "online": "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx",
    "vad": "speech_fsmn_vad_zh-cn-16k-common-onnx",
    "punc": "punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727-onnx",
}
for folder, name in models.items():
    snapshot_download(
        "iic/" + name,
        local_dir="models/" + folder,
        allow_patterns=["model_quant.onnx", "decoder_quant.onnx", "config.yaml", "tokens.json", "am.mvn"],
    )
PY
```

## 3. Start recognition

```bash
./build/bin/paraformer-server --port-id 10100 \
  --model-dir models/offline --online-model-dir models/online --quantize true \
  --vad-dir models/vad --vad-quant true \
  --punc-dir models/punc --punc-quant true
```

Wait for `Server listening`. In a second terminal, start at the repository
root. Generate the Python modules on the first run or after changing the
[protocol](../python/grpc/proto/Readme.md).

```bash
cd runtime/python/grpc
python -m pip install -r requirements.txt
python -m grpc_tools.protoc -I ./proto --python_out=. --grpc_python_out=. ./proto/paraformer.proto
python grpc_main_client.py --host 127.0.0.1 --port 10100 --wav_path ../../funasr_api/asr_example.wav
```

Look for `[receive]` lines. With the supplied Mandarin recording, the
two-pass result should include “欢迎大家来体验”. Online text is provisional.
Use the corrected text for that utterance instead of appending it to the
online transcript. A silent recording may end without a text response.
See the [Python client](../python/grpc/Readme.md) for chunk timing.

## Acknowledge
1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We acknowledge burkliu (刘柏基, liubaiji@xverse.cn) for contributing the grpc service.
