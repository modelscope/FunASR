# FunASR for OpenClaw

Stream microphone or telephony audio to a self-hosted FunASR WebSocket server.
For **Control UI dictation**, [download the CPU kit](https://www.funasr.com/downloads/openclaw/89a2b5853c72/FunASR-OpenClaw.zip)
and follow the [setup guide](https://www.funasr.com/en/docs/agent-integration.html#openclaw)
([中文](https://www.funasr.com/docs/agent-integration.html#openclaw)). The kit
includes the experimental plugin, the Python server and a configuration example.
No carrier account or plugin build is required.

For **recorded voice messages**, use the
[voice note setup](https://github.com/modelscope/FunASR/blob/main/docs/agent_integration.md#recorded-voice-notes)
([中文](https://github.com/modelscope/FunASR/blob/main/docs/agent_integration_zh.md#语音消息)).
That path needs no realtime plugin.

## Compatibility

Tested with the released OpenClaw 2026.12.21 package and Node 24.24 on Linux.
The adapter uses the public `openclaw/plugin-sdk/websocket-runtime` client to
negotiate the `binary` subprotocol required by FunASR. No host patch is needed.
The original [SDK proposal](https://github.com/openclaw/openclaw/pull/118977)
was closed without merging on 2026-10-31. Older adapters that relied on that
proposal can fail with HTTP 400 even after successful plugin registration.

Use the kit or build from this repository. This package is not published to
npm or ClawHub. We tested the released browser dictation session with a
recording, Gateway request handlers and a CPU server. The test used an
in-process connection instead of Gateway login and network transport.
A live carrier call has not been verified.

## Start FunASR

Follow the [Python WebSocket server guide](https://github.com/modelscope/FunASR/tree/main/runtime/python/websocket)
to set up the models. For a Gateway on the same machine, run this from the
FunASR repository root and wait for the server to start.

```bash
python runtime/python/websocket/funasr_wss_server.py --host 127.0.0.1 --port 10095 --certfile ""
```

Keep this unencrypted test endpoint on loopback. For a remote server use a
trusted `wss://` endpoint and forward the WebSocket subprotocol through the proxy.

## Build and test

Use a Node version supported by your OpenClaw installation. From the repository root:

```bash
cd integrations/openclaw
npm ci
export OPENCLAW_ROOT="$(npm root -g)/openclaw"
npm test
```

For a non-global install, set `OPENCLAW_ROOT` to the directory containing
OpenClaw's `package.json`. Tests use the installed SDK or a development checkout.

To check recognition without a phone account, install FFmpeg and run the
following in the same shell. This sends the repository's short Mandarin
recording to `127.0.0.1` only, without an API key. It exercises all three modes.

```bash
FUNASR_TEST_PORT=10095 npm test
```

## Install the local build

Run `npm pack` in `integrations/openclaw`. Review the archive before installing.
The command below approves this local source and its declared capabilities.
It can replace an existing plugin with the same ID.

```bash
npm pack
openclaw plugins install ./openclaw-funasr-0.1.0.tgz --force --accept-capabilities
openclaw plugins inspect funasr --runtime --json
```

Look for `status: "loaded"` and `funasr` in `realtimeTranscriptionProviderIds`.
Reload the Gateway after changing its configuration.

## Configure OpenClaw

For an existing [Voice Call streaming setup](https://docs.openclaw.ai/plugins/voice-call/realtime-and-streaming#streaming-transcription)
using Twilio Media Streams, merge the following fields into your existing
configuration. Keep the carrier settings and enable only one audio mode.
The carrier still handles call audio even when recognition is local.

```json
{
  "plugins": {
    "entries": {
      "voice-call": {
        "config": {
          "streaming": {
            "enabled": true,
            "provider": "funasr",
            "providers": {
              "funasr": {
                "baseUrl": "ws://127.0.0.1:10095",
                "mode": "2pass",
                "useItn": true
              }
            }
          }
        }
      }
    }
  }
}
```

| Option | Default | Description |
| --- | --- | --- |
| `baseUrl` | `FUNASR_WS_URL` | WebSocket endpoint. HTTP and HTTPS URLs are converted to WS and WSS. |
| `apiKey` | `FUNASR_API_KEY` | Optional Bearer token for a reverse proxy. Keep it out of the URL. |
| `mode` | `2pass` | `online` for quick updates, `offline` for completed segments, or `2pass` for both |
| `hotwords` | empty | FunASR hotword string |
| `useItn` | `true` | Enable inverse text normalization |

## Verified behavior

The local check converted 8 kHz G.711 mu-law input into 16 kHz PCM, delivered
60 ms frames, and flushed the final short frame before ending input. In
`2pass` mode, 278 input packets produced seven partial updates and one final
transcript. In `online` mode the server ended with a separate acknowledgement
without text. The adapter committed the accumulated text once. In `offline`
mode it delivered the completed transcript without interim updates.

## License

MIT
