# gRPC protocol

The [proto definition](./paraformer.proto) defines the bidirectional streaming `ASR.Recognize` RPC. Generate the Python modules using the [client setup](../Readme.md) before running the example.

```proto
message Request {
  DecodeMode mode = 1;       // offline, online, or two_pass
  WavFormat wav_format = 2;  // pcm
  int32 sampling_rate = 3;
  repeated int32 chunk_size = 4;
  bool is_final = 5;
  bytes audio_data = 6;
}

message Response {
  DecodeMode mode = 1;
  string text = 2;
  bool is_final = 3;
}
```

The example client sends the mode, format, sample rate and, for online and two-pass modes, chunk size in the first packet. It sends PCM audio bytes in each packet and sets `is_final` on the last packet.
