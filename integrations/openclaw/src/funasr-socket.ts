// The released transcription helper does not pass WebSocket subprotocols.
// Use the host's public WebSocket constructor so it verifies the server's choice.
import type {
  RealtimeTranscriptionSession,
  RealtimeTranscriptionSessionCreateRequest,
} from "openclaw/plugin-sdk/realtime-transcription";
import { WebSocket } from "openclaw/plugin-sdk/websocket-runtime";

export type FunAsrTransport = {
  sendBinary: (audio: Buffer) => void;
  sendJson: (message: object) => void;
  closeNow: () => void;
};

type Options<Event> = {
  callbacks: RealtimeTranscriptionSessionCreateRequest;
  url: string;
  apiKey?: string;
  onOpen: (transport: FunAsrTransport, reconnecting: boolean) => void;
  sendAudio: (audio: Buffer, transport: FunAsrTransport) => void;
  onClose: (transport: FunAsrTransport) => void;
  onMessage: (event: Event, transport: FunAsrTransport) => void;
};

const MAX_QUEUE = 2 * 1024 * 1024;
const MAX_BUFFERED = 1024 * 1024;
const MAX_RETRIES = 3;

export function createFunAsrSocket<Event>(options: Options<Event>): RealtimeTranscriptionSession {
  const { callbacks } = options;
  let socket: InstanceType<typeof WebSocket> | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let attempts = 0;
  let ready = false;
  let closing = false;
  let closed = false;
  let queued: Buffer[] = [];
  let queuedBytes = 0;

  function report(error: Error) {
    try {
      callbacks.onError?.(error);
    } catch {
      // A host error listener must not interrupt socket cleanup.
    }
  }

  function finish(error?: Error) {
    if (closed) return;
    closed = true;
    ready = false;
    clearTimeout(timer);
    queued = [];
    queuedBytes = 0;
    const previous = socket;
    socket = undefined;
    previous?.terminate();
    if (error) report(error);
    try {
      callbacks.onClose?.();
    } catch {
      report(new Error("FunASR close callback failed"));
    }
  }

  function current() {
    if (closed) return false;
    try {
      callbacks.assertCurrent?.();
      return true;
    } catch {
      finish(new Error("FunASR transcription session is no longer current"));
      return false;
    }
  }

  function send(data: string | Buffer) {
    if (!current() || socket?.readyState !== WebSocket.OPEN) return;
    if (socket.bufferedAmount + Buffer.byteLength(data) > MAX_BUFFERED) {
      finish(new Error("FunASR WebSocket send buffer exceeded its limit"));
      return;
    }
    socket.send(data);
  }

  const transport: FunAsrTransport = {
    sendBinary: send,
    sendJson: (message) => send(JSON.stringify(message)),
    closeNow: () => finish(),
  };

  function retry() {
    if (closing || !current()) return;
    if (attempts === MAX_RETRIES) {
      finish(new Error("FunASR realtime transcription reconnect limit reached"));
      return;
    }
    timer = setTimeout(() => {
      connectSocket(true).catch(retry);
    }, 1000 * 2 ** attempts++);
  }

  function connectSocket(reconnecting: boolean): Promise<void> {
    return new Promise((resolve, reject) => {
      if (closing || !current()) return resolve();
      const ws = new WebSocket(options.url, ["binary"], {
        headers: options.apiKey ? { Authorization: `Bearer ${options.apiKey}` } : undefined,
        handshakeTimeout: 10_000,
        maxPayload: 16 * 1024 * 1024,
        perMessageDeflate: false,
      });
      socket = ws;
      let openedAt = 0;
      ws.once("open", () => {
        if (ws !== socket || !current()) return;
        openedAt = Date.now();
        try {
          options.onOpen(transport, reconnecting);
          ready = !closed;
          for (const audio of queued) {
            if (!ready) break;
            options.sendAudio(audio, transport);
          }
          queued = [];
          queuedBytes = 0;
          resolve();
        } catch {
          const error = new Error("FunASR session setup failed");
          finish(error);
          reject(error);
        }
      });
      ws.on("message", (data) => {
        if (ws !== socket || !current()) return;
        try {
          const event = JSON.parse(data.toString());
          if (!event || typeof event !== "object" || Array.isArray(event)) {
            finish(new Error("Invalid FunASR WebSocket response"));
            return;
          }
          options.onMessage(event, transport);
        } catch (error) {
          finish(new Error(error instanceof SyntaxError
            ? "Invalid FunASR WebSocket response"
            : "FunASR response handler failed"));
        }
      });
      ws.on("error", (error) => {
        if (ws === socket && openedAt && !closing) report(error);
      });
      ws.once("close", () => {
        if (ws !== socket) return resolve();
        socket = undefined;
        ready = false;
        if (!openedAt) {
          reject(new Error("FunASR connection failed. Check the endpoint and binary subprotocol."));
          return;
        }
        if (closing) return finish(new Error("FunASR closed before the final acknowledgement"));
        if (Date.now() - openedAt >= 30_000) attempts = 0;
        retry();
      });
    });
  }

  return {
    async connect() {
      clearTimeout(timer);
      const previous = socket;
      socket = undefined;
      previous?.terminate();
      attempts = 0;
      ready = closing = closed = false;
      try {
        await connectSocket(false);
      } catch (error) {
        finish(error as Error);
        throw error;
      }
    },
    isConnected: () => ready,
    sendAudio(audio) {
      if (closing || !audio.length || !current()) return;
      if (ready) {
        try {
          options.sendAudio(audio, transport);
        } catch {
          finish(new Error("FunASR audio send failed"));
        }
        return;
      }
      if (queuedBytes + audio.length > MAX_QUEUE) {
        finish(new Error("FunASR queued audio exceeded its limit"));
        return;
      }
      queued.push(Buffer.from(audio));
      queuedBytes += audio.length;
    },
    close() {
      if (closing || !current()) return;
      closing = true;
      if (!ready) {
        finish(queuedBytes ? new Error("FunASR closed with unsent audio") : undefined);
        return;
      }
      ready = false;
      timer = setTimeout(() => finish(new Error("FunASR final response timed out")), 5_000);
      try {
        options.onClose(transport);
      } catch {
        finish(new Error("FunASR could not finalize audio"));
      }
    },
  };
}
