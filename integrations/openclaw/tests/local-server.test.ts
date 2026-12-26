// Opt in with a local server. Never send the fixture or credentials during unit tests.
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { expect, it, vi } from "vitest";
import { buildFunAsrRealtimeTranscriptionProvider } from "../src/realtime-transcription-provider.js";

const port = process.env.FUNASR_TEST_PORT?.trim();

it.runIf(port)("streams the repository sample through a local FunASR server", async () => {
  if (!port || !/^\d+$/.test(port) || Number(port) < 1 || Number(port) > 65535) {
    throw new Error("FUNASR_TEST_PORT must be a local port number");
  }
  const file = resolve(import.meta.dirname, "../../../runtime/funasr_api/asr_example.wav");
  const audio = execFileSync("ffmpeg", [
    "-v", "error", "-i", file, "-ar", "8000", "-ac", "1", "-f", "mulaw", "pipe:1",
  ]);
  vi.stubEnv("FUNASR_API_KEY", "");
  try {
    for (const mode of ["2pass", "online", "offline"]) {
      const errors: Error[] = [];
      const finals: string[] = [];
      const partials: string[] = [];
      const onClose = vi.fn();
      const session = buildFunAsrRealtimeTranscriptionProvider().createSession({
        providerConfig: { baseUrl: `ws://127.0.0.1:${port}`, mode },
        onError: (error) => errors.push(error),
        onPartial: (text) => partials.push(text),
        onTranscript: (text) => finals.push(text),
        onClose,
      });
      await session.connect();
      try {
        for (let offset = 0; offset < audio.length; offset += 160) {
          session.sendAudio(audio.subarray(offset, offset + 160));
          await delay(20);
        }
      } finally {
        session.close();
      }
      await vi.waitFor(() => expect(onClose).toHaveBeenCalledTimes(1), { timeout: 6000 });
      expect(errors, mode).toEqual([]);
      expect(finals.join("").trim(), mode).not.toBe("");
      if (mode !== "offline") expect(partials.length, mode).toBeGreaterThan(0);
      console.log(mode, partials.length, "partial updates,", finals.join(""));
    }
  } finally {
    vi.unstubAllEnvs();
  }
}, 75_000);
