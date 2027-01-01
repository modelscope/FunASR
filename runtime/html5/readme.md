([简体中文](./readme_zh.md) | English)

# Transcribe your microphone in a browser

The browser captures audio. The Python server streams a draft, then corrects it in a second pass. Both servers below listen on loopback. Check the ASR address before recording because the page sends audio there.

## Try it on a local CPU

Activate the same Python virtual environment in two terminals on one machine. In both terminals, start in the directory containing your `FunASR` checkout. If you need a copy, run `git clone --depth 1 https://github.com/modelscope/FunASR.git` first.

**Terminal A** starts speech recognition. The first run downloads several GB of models.

```bash
python -m pip install funasr torch torchaudio scipy "websockets>=11"
python FunASR/runtime/python/websocket/funasr_wss_server.py --host 127.0.0.1 --port 10095 --ngpu 0 --device cpu --certfile ""
```

**Terminal B** serves the browser client. Wait for `WS server started` in terminal A, then run the following command.

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory FunASR/runtime/html5/static
```

1. Open <http://127.0.0.1:8000/> and check that the ASR address reads `ws://127.0.0.1:10095/`.
2. Keep 麦克风 (microphone) and `2pass` selected. Click 连接 (Connect), then 开始 (Start) and allow microphone access.
3. Say a sentence, pause, click 停止 (Stop) and wait for the text to update. Reconnect for another recording. Press Ctrl+C in both terminals when finished.

If you cannot record, check browser permissions. You can also select 文件 (File), choose `FunASR/runtime/funasr_api/asr_example.wav` and click 连接. To check just the server, [try the handshake and sample WAV from the command line](https://www.funasr.com/en/deploy/realtime.html#commands).

## Connect to an existing server

You can also open [static/index.html](./static/index.html) directly and enter your WebSocket address. A local file defaults to loopback. HTTP and HTTPS pages default to WS and WSS respectively on the page host at port 10095.

Use the unencrypted setup above only on loopback. For other devices, use a trusted HTTPS page and a WSS endpoint with access controls. The optional [Flask page server](./h5Server.py) requires your own certificate and key for HTTPS. See the [Python server](../python/websocket/) and [C++ deployment guide](../docs/SDK_tutorial_zh.md).

## Acknowledgements

1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We acknowledge [AiHealthx](http://www.aihealthx.com/) for contributing the html5 demo.
