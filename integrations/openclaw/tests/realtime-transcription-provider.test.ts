// FunASR tests cover the official realtime WebSocket protocol adapter.
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import type { OpenClawConfig } from "openclaw/plugin-sdk/config-contracts";
import { afterEach, describe, expect, it, vi } from "vitest";
import type WebSocket from "ws";
import type { RawData } from "ws";
import { WebSocketServer } from "ws";
import { buildFunAsrRealtimeTranscriptionProvider } from "../src/realtime-transcription-provider.js";

let cleanup: (() => Promise<void>) | undefined;

function rawDataToBuffer(data: RawData): Buffer {
  if (Buffer.isBuffer(data)) {
    return data;
  }
  if (Array.isArray(data)) {
    return Buffer.concat(data);
  }
  return Buffer.from(data);
}

function parseClientMessage(data: RawData): Record<string, unknown> {
  return JSON.parse(rawDataToBuffer(data).toString("utf8")) as Record<string, unknown>;
}

async function createFunAsrServer(params: {
  refuseProtocol?: boolean;
  onConnection?: (ws: WebSocket) => void;
  onRequest?: (url: URL, headers: Record<string, string | string[] | undefined>) => void;
}) {
  const server = createServer();
  const wss = new WebSocketServer({
    noServer: true,
    maxPayload: 1024 * 1024,
    handleProtocols: params.refuseProtocol ? () => false : undefined,
  });
  const clients = new Set<WebSocket>();

  server.on("upgrade", (request, socket, head) => {
    params.onRequest?.(new URL(request.url ?? "/", "http://127.0.0.1"), request.headers);
    wss.handleUpgrade(request, socket, head, (ws) => {
      clients.add(ws);
      ws.on("close", () => clients.delete(ws));
      params.onConnection?.(ws);
    });
  });

  await new Promise<void>((resolve) => {
    server.listen(0, "127.0.0.1", () => resolve());
  });
  const port = (server.address() as AddressInfo).port;
  cleanup = async () => {
    for (const ws of clients) {
      ws.terminate();
    }
    await new Promise<void>((resolve) => {
      wss.close(() => resolve());
    });
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
  };
  return { baseUrl: `http://127.0.0.1:${port}/asr` };
}

describe("buildFunAsrRealtimeTranscriptionProvider", () => {
  afterEach(async () => {
    await cleanup?.();
    cleanup = undefined;
    vi.unstubAllEnvs();
  });

  it("normalizes nested provider config", () => {
    const provider = buildFunAsrRealtimeTranscriptionProvider();
    const resolved = provider.resolveConfig?.({
      cfg: {} as OpenClawConfig,
      rawConfig: {
        providers: {
          funasr: {
            base_url: "ws://127.0.0.1:10095/asr",
            api_key: "proxy-token",
            mode: "online",
            hotwords: "OpenClaw,FunASR",
            use_itn: "false",
          },
        },
      },
    });

    expect(resolved).toEqual({
      apiKey: "proxy-token",
      baseUrl: "ws://127.0.0.1:10095/asr",
      hotwords: "OpenClaw,FunASR",
      mode: "online",
      useItn: false,
    });
  });

  it("uses environment fallbacks without requiring an API key", () => {
    vi.stubEnv("FUNASR_WS_URL", "wss://asr.example.test/socket");
    vi.stubEnv("FUNASR_API_KEY", "env-token");
    const provider = buildFunAsrRealtimeTranscriptionProvider();

    expect(provider.isConfigured({ providerConfig: {} })).toBe(true);
    expect(() => provider.createSession({ providerConfig: {} })).not.toThrow();
  });

  it("requires an explicit FunASR endpoint", () => {
    vi.stubEnv("FUNASR_WS_URL", "");
    const provider = buildFunAsrRealtimeTranscriptionProvider();

    expect(provider.isConfigured({ providerConfig: {} })).toBe(false);
    expect(() => provider.createSession({ providerConfig: {} })).toThrow(
      "FunASR WebSocket URL missing",
    );
  });

  it.each(["not a url", "ftp://files.example.test/private-marker"])(
    "rejects and redacts invalid endpoint %s",
    (baseUrl) => {
      const provider = buildFunAsrRealtimeTranscriptionProvider();
      try {
        provider.createSession({ providerConfig: { baseUrl } });
        throw new Error("expected rejection");
      } catch (error) {
        const message = (error as Error).message;
        expect(message).toMatch(/^Invalid FunASR WebSocket URL:/);
        expect(message).not.toContain("private-marker");
      }
    },
  );

  it("sends protocol setup before converted 16 kHz PCM audio", async () => {
    const frames: Array<{ binary: boolean; data: Buffer }> = [];
    let authorization: string | string[] | undefined;
    let subprotocol: string | string[] | undefined;
    const server = await createFunAsrServer({
      onRequest: (_url, headers) => {
        authorization = headers.authorization;
        subprotocol = headers["sec-websocket-protocol"];
      },
      onConnection: (ws) => {
        ws.on("message", (data, binary) => frames.push({ binary, data: rawDataToBuffer(data) }));
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: {
        apiKey: "proxy-token",
        baseUrl: server.baseUrl,
        hotwords: "OpenClaw,FunASR",
      },
    });

    await session.connect();
    session.sendAudio(Buffer.alloc(160, 0xff));
    session.sendAudio(Buffer.alloc(160, 0xff));
    session.sendAudio(Buffer.alloc(160, 0xff));
    await vi.waitFor(() => expect(frames).toHaveLength(2));
    session.close();

    expect(authorization).toBe("Bearer proxy-token");
    expect(subprotocol).toBe("binary");
    expect(frames[0]?.binary).toBe(false);
    expect(parseClientMessage(frames[0]!.data)).toEqual({
      audio_fs: 16000,
      chunk_interval: 10,
      chunk_size: [5, 10, 5],
      decoder_chunk_look_back: 1,
      encoder_chunk_look_back: 4,
      hotwords: "OpenClaw,FunASR",
      is_speaking: true,
      itn: true,
      mode: "2pass",
      wav_format: "pcm",
      wav_name: "openclaw",
    });
    expect(frames[1]?.binary).toBe(true);
    expect(frames[1]?.data).toHaveLength(1_920);
  });

  it("flushes a short PCM tail before the end-of-input control", async () => {
    const frames: Array<{ binary: boolean; data: Buffer }> = [];
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.on("message", (data, binary) => {
          frames.push({ binary, data: rawDataToBuffer(data) });
          if (!binary && parseClientMessage(data).is_end === true) {
            ws.send(JSON.stringify({ mode: "2pass", is_final: true, is_end: true }));
          }
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
    });

    await session.connect();
    session.sendAudio(Buffer.alloc(160, 0xff));
    session.sendAudio(Buffer.alloc(160, 0xff));
    session.close();
    await vi.waitFor(() => expect(frames).toHaveLength(3));

    expect(frames[1]?.binary).toBe(true);
    expect(frames[1]?.data).toHaveLength(1_280);
    expect(frames[2]?.binary).toBe(false);
    expect(parseClientMessage(frames[2]!.data)).toEqual({ is_end: true, is_speaking: false });
  });

  it("accumulates 2pass partials and replaces them with the offline final", async () => {
    const onPartial = vi.fn();
    const onSpeechStart = vi.fn();
    const onTranscript = vi.fn();
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.once("message", () => {
          ws.send(JSON.stringify({ mode: "2pass-online", text: "hello " }));
          ws.send(JSON.stringify({ mode: "2pass-online", text: "world" }));
          ws.send(JSON.stringify({ mode: "2pass-offline", text: "hello world", is_final: true }));
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
      onPartial,
      onSpeechStart,
      onTranscript,
    });

    await session.connect();
    await vi.waitFor(() => expect(onTranscript).toHaveBeenCalledWith("hello world"));
    session.close();

    expect(onPartial.mock.calls.map(([text]) => text)).toEqual(["hello", "hello world"]);
    expect(onSpeechStart).toHaveBeenCalledTimes(1);
    expect(onTranscript).toHaveBeenCalledTimes(1);
  });

  it("commits accumulated online text when the server marks it final", async () => {
    const onTranscript = vi.fn();
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.once("message", () => {
          ws.send(JSON.stringify({ mode: "online", text: "ni " }));
          ws.send(JSON.stringify({ mode: "online", text: "hao", is_final: true }));
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl, mode: "online" },
      onTranscript,
    });

    await session.connect();
    await vi.waitFor(() => expect(onTranscript).toHaveBeenCalledWith("ni hao"));
    session.close();
  });

  it("requests explicit end-of-input and closes on the server acknowledgement", async () => {
    const controls: Array<Record<string, unknown>> = [];
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.on("message", (data, binary) => {
          if (binary) {
            return;
          }
          const message = parseClientMessage(data);
          controls.push(message);
          if (message.is_end === true) {
            ws.send(JSON.stringify({ mode: "2pass", is_final: true, is_end: true }));
          }
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
    });

    await session.connect();
    session.close();
    await vi.waitFor(() => expect(controls.at(-1)?.is_end).toBe(true));

    expect(controls.at(-1)).toEqual({ is_end: true, is_speaking: false });
    expect(session.isConnected()).toBe(false);
  });

  it("surfaces a failed final acknowledgement", async () => {
    const onError = vi.fn();
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.on("message", (data, binary) => {
          if (!binary && parseClientMessage(data).is_end === true) {
            ws.send(
              JSON.stringify({
                mode: "2pass",
                is_final: false,
                is_end: true,
                error: "offline inference failed",
              }),
            );
          }
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
      onError,
    });

    await session.connect();
    session.close();
    await vi.waitFor(() =>
      expect(onError).toHaveBeenCalledWith(
        expect.objectContaining({
          message: "FunASR server failed to finalize input: offline inference failed",
        }),
      ),
    );
  });

  it("closes a stream that exceeds the retained transcript bound", async () => {
    const onError = vi.fn();
    const server = await createFunAsrServer({
      onConnection: (ws) => {
        ws.once("message", () => {
          ws.send(JSON.stringify({ mode: "online", text: "x".repeat(300 * 1024) }));
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl, mode: "online" },
      onError,
    });

    await session.connect();
    await vi.waitFor(() =>
      expect(onError).toHaveBeenCalledWith(
        expect.objectContaining({
          message: expect.stringContaining("retained transcript exceeded"),
        }),
      ),
    );
  });

  it("rejects a server that does not negotiate binary", async () => {
    const onError = vi.fn();
    const server = await createFunAsrServer({ refuseProtocol: true });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
      onError,
    });
    await expect(session.connect()).rejects.toThrow("binary");
    expect(session.isConnected()).toBe(false);
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it.each([
    { finalText: "", failure: false, expected: ["hello"] },
    { finalText: " world", failure: false, expected: ["hello world"] },
    { finalText: "", failure: true, expected: [] },
  ])("ends an online stream once with $expected", async ({ finalText, failure, expected }) => {
    const onTranscript = vi.fn();
    const onClose = vi.fn();
    const onError = vi.fn();
    const server = await createFunAsrServer({
      onConnection(ws) {
        ws.on("message", (data, binary) => {
          if (binary || !parseClientMessage(data).is_end) return;
          ws.send(JSON.stringify({ mode: "online", text: "hello", is_final: false }));
          if (finalText) {
            ws.send(JSON.stringify({ mode: "online", text: finalText, is_final: true }));
          }
          ws.send(JSON.stringify({ mode: "online", is_end: true, is_final: !failure }));
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl, mode: "online" },
      onTranscript,
      onClose,
      onError,
    });
    await session.connect();
    session.close();
    session.close();
    await vi.waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(onTranscript.mock.calls.map(([text]) => text)).toEqual(expected);
    expect(onError).toHaveBeenCalledTimes(failure ? 1 : 0);
  });

  it("keeps all offline turns and a failed acknowledgement after close", async () => {
    const onTranscript = vi.fn();
    const onError = vi.fn();
    const server = await createFunAsrServer({
      onConnection(ws) {
        ws.on("message", (data, binary) => {
          if (binary || !parseClientMessage(data).is_end) return;
          for (const text of ["one", "two"]) {
            ws.send(JSON.stringify({ mode: "2pass-offline", text, is_final: true }));
          }
          ws.send(JSON.stringify({ is_final: false, is_end: true, error: "incomplete" }));
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
      onTranscript,
      onError,
    });
    await session.connect();
    session.close();
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(1));
    expect(onTranscript.mock.calls.map(([text]) => text)).toEqual(["one", "two"]);
    expect(onError.mock.calls[0][0].message).toContain("incomplete");
  });

  it("renegotiates binary and never joins speech across a dropped connection", async () => {
    const protocols: string[] = [];
    const frames: string[] = [];
    const onPartial = vi.fn();
    const onError = vi.fn();
    const onTranscript = vi.fn();
    let first: WebSocket;
    const server = await createFunAsrServer({
      onConnection(ws) {
        protocols.push(ws.protocol);
        const initial = protocols.length === 1;
        if (initial) first = ws;
        ws.on("message", (data, binary) => {
          if (binary) {
            frames.push("audio-" + rawDataToBuffer(data).length);
            ws.send(JSON.stringify({ mode: "online", text: "new", is_final: true }));
          } else if (parseClientMessage(data).is_speaking) {
            frames.push("setup");
            if (initial) ws.send(JSON.stringify({ mode: "online", text: "old" }));
          } else {
            ws.send(JSON.stringify({ mode: "online", is_final: true, is_end: true }));
          }
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl, mode: "online" },
      onPartial, onTranscript, onError,
    });
    await session.connect();
    await vi.waitFor(() => expect(onPartial).toHaveBeenCalledWith("old"));
    session.sendAudio(Buffer.alloc(320, 0xff));
    first!.terminate();
    await vi.waitFor(() => expect(session.isConnected()).toBe(false));
    session.sendAudio(Buffer.alloc(160, 0xff));
    await vi.waitFor(() => expect(onTranscript).toHaveBeenCalledWith("new"), { timeout: 4000 });
    session.close();
    expect(protocols).toEqual(["binary", "binary"]);
    expect(frames).toEqual(["setup", "setup", "audio-1920"]);
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onError.mock.calls[0][0].message).toContain("discarded");
  });

  it("stops before sending audio from a stale session", async () => {
    const onError = vi.fn();
    const onClose = vi.fn();
    let current = true;
    const server = await createFunAsrServer({});
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl },
      assertCurrent() {
        if (!current) throw new Error("expired");
      },
      onClose,
      onError,
    });
    await session.connect();
    current = false;
    session.sendAudio(Buffer.alloc(480));
    expect(session.isConnected()).toBe(false);
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("bounds audio queued during the handshake", async () => {
    const onError = vi.fn();
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: (await createFunAsrServer({})).baseUrl },
      onError,
    });
    const connecting = session.connect();
    session.sendAudio(Buffer.alloc(2 * 1024 * 1024 + 1));
    await connecting;
    expect(session.isConnected()).toBe(false);
    expect(onError.mock.calls[0][0].message).toContain("queued audio");
  });

  it.each(["null", "[]", "not json", '{"mode":"online","text":"hello"}'])(
    "contains malformed responses and exceptions from host callbacks (%s)",
    async (payload) => {
      const onError = vi.fn(() => { throw new Error("listener failed"); });
      const onClose = vi.fn();
      const server = await createFunAsrServer({
        onConnection(ws) {
          ws.once("message", () => ws.send(payload));
        },
      });
      const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
        providerConfig: { baseUrl: server.baseUrl, mode: "online" },
        onPartial: () => { throw new Error("partial listener failed"); },
        onError,
        onClose,
      });
      await session.connect();
      await vi.waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
      expect(session.isConnected()).toBe(false);
      expect(onError).toHaveBeenCalledTimes(1);
    },
  );

  it("reports a missing final acknowledgement instead of silently losing speech", async () => {
    const onTranscript = vi.fn();
    const onError = vi.fn();
    const onClose = vi.fn();
    const server = await createFunAsrServer({
      onConnection(ws) {
        ws.on("message", (data, binary) => {
          if (!binary && parseClientMessage(data).is_end) {
            ws.send(JSON.stringify({ mode: "online", text: "unfinished" }));
            ws.close(1000);
          }
        });
      },
    });
    const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
      providerConfig: { baseUrl: server.baseUrl, mode: "online" },
      onTranscript,
      onError,
      onClose,
    });
    await session.connect();
    session.close();
    await vi.waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(onTranscript).not.toHaveBeenCalled();
    expect(onError.mock.calls[0][0].message).toContain("before the final acknowledgement");
  });
});
