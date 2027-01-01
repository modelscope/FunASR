# GRPC python Client for 2pass decoding
The client can send streaming or full audio data to server as you wish, and get transcribed text once the server respond (depends on mode)

In the demo client, audio_chunk_duration is set to 1000ms, and send_interval is set to 100ms

### 1. Install the requirements
```shell
git clone https://github.com/modelscope/FunASR.git && cd FunASR/runtime/python/grpc
python -m pip install -r requirements.txt
```

### 2. Generate protobuf files
Run this on the first checkout, and again after changing [paraformer.proto](./proto/paraformer.proto). The requirements above include `grpcio-tools`, which provides the generator.
```shell
python -m grpc_tools.protoc -I ./proto --python_out=. --grpc_python_out=. ./proto/paraformer.proto
```
This creates `paraformer_pb2.py` and `paraformer_pb2_grpc.py` locally. See the [protocol guide](./proto/Readme.md) for the message fields.

### 3. Start grpc client
```
# Start client.
python grpc_main_client.py --host 127.0.0.1 --port 10100 --wav_path /path/to/your_test_wav.wav
```

## Acknowledge
1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We acknowledge burkliu (刘柏基, liubaiji@xverse.cn) for contributing the grpc service.
