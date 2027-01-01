(简体中文 | [English](./readme.md))

# 用麦克风实时转写

浏览器采集音频，Python 服务先返回实时初稿，再用第二遍识别修正文字。下面的两个服务都只监听本机。请先确认页面上的识别地址，音频会发往该地址。

## 在本机 CPU 上试用

准备一个 Python 虚拟环境，在同一台机器的两个终端中激活它。两个终端都从包含 `FunASR` 的目录开始。还没有源码时，请先运行 `git clone --depth 1 https://github.com/modelscope/FunASR.git`。

**终端 A** 启动识别服务。首次启动需要联网下载模型，请预留数 GB 空间。

```bash
python -m pip install funasr torch torchaudio scipy "websockets>=11"
python FunASR/runtime/python/websocket/funasr_wss_server.py --host 127.0.0.1 --port 10095 --ngpu 0 --device cpu --certfile ""
```

**终端 B** 等待终端 A 显示 `WS server started` 后启动网页。

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory FunASR/runtime/html5/static
```

1. 打开 <http://127.0.0.1:8000/>，确认识别地址为 `ws://127.0.0.1:10095/`。
2. 保留「麦克风」和 `2pass`，点「连接」，再点「开始」并允许使用麦克风。
3. 说一句话，稍作停顿后点「停止」，等待文字更新。再次录音前请重新连接。结束时在两个终端分别按 Ctrl+C。

无法录音时，请检查浏览器权限。也可以先选「文件」，选择 `FunASR/runtime/funasr_api/asr_example.wav` 后点「连接」。[握手和命令行录音测试](https://www.funasr.com/deploy/realtime.html#commands)可以帮你单独检查服务端。

## 连接已有服务

也可以打开 [static/index.html](./static/index.html) 并填写实际的 WebSocket 地址。直接打开文件默认连接本机；HTTP 或 HTTPS 页面默认连接同主机的 10095 端口，分别使用 WS 或 WSS。

上面的明文连接仅供本机使用。跨设备请使用受信任的 HTTPS 页面和带访问控制的 WSS 服务。[h5Server.py](./h5Server.py) 是可选的 Flask 静态页面服务，使用时需自行提供证书和密钥。详见 [Python 服务](../python/websocket/) 和 [C++ 部署指南](../docs/SDK_tutorial_zh.md)。

## Acknowledgements

1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We acknowledge [AiHealthx](http://www.aihealthx.com/) for contributing the html5 demo.
