// Node.js transcription model for the Vercel AI SDK. Use the packaged funasr-server.
import { Buffer } from "node:buffer";

/** @param {unknown} value @param {"text" | "word"} key */
function timings(value, key) {
  if (!Array.isArray(value)) throw new Error("Missing FunASR timings");
  return value.map(item => {
    if (!item || typeof item[key] !== "string" ||
        !Number.isFinite(item.start) || !Number.isFinite(item.end) ||
        item.start < 0 || item.end <= item.start) {
      throw new Error("Invalid FunASR timing");
    }
    return { text: item[key], startSecond: item.start, endSecond: item.end };
  });
}

/**
 * Pass a trusted server URL ending in /v1. The default is local SenseVoice.
 * @returns {Extract<import("ai").TranscriptionModel, { specificationVersion: "v4" }>}
 */
export function funasrTranscription({
  baseURL = "http://127.0.0.1:8000/v1",
  model = "sensevoice",
} = {}) {
  const url = baseURL.replace(/\/+$/, "") + "/audio/transcriptions";
  return {
    specificationVersion: "v4",
    provider: "funasr",
    modelId: model,
    async doGenerate({ audio, mediaType, timestampGranularities, headers, abortSignal }) {
      const data = typeof audio === "string" ? Buffer.from(audio, "base64") : audio;
      const type = mediaType.split(";")[0].toLowerCase();
      const ext = type === "audio/mpeg" ? "mp3" : type.split("/")[1];
      if (!/^[a-z0-9-]+$/.test(ext ?? "")) throw new Error("Invalid media type");
      const form = new FormData();
      form.set("file", new Blob([new Uint8Array(data)], { type }), "audio." + ext);
      form.set("model", model);
      form.set("response_format", "verbose_json");
      // A word-only request can omit segments. Keep both for the AI SDK.
      const wantWords = timestampGranularities?.includes("word");
      form.append("timestamp_granularities[]", "segment");
      if (wantWords) form.append("timestamp_granularities[]", "word");

      const requestHeaders = new Headers();
      for (const [name, value] of Object.entries(headers ?? {})) {
        if (value != null) requestHeaders.set(name, value);
      }
      requestHeaders.delete("content-type"); // fetch sets the multipart boundary.
      const timestamp = new Date();
      const response = await fetch(url, {
        method: "POST", headers: requestHeaders, body: form,
        redirect: "error", signal: abortSignal,
      });
      if (!response.ok) {
        await response.body?.cancel();
        throw new Error("FunASR transcription failed (HTTP " + response.status + ")");
      }

      const result = await response.json();
      if (typeof result?.text !== "string") throw new Error("Invalid FunASR transcript");
      const segments = timings(result.segments, "text");
      const words = result.words == null ? undefined : timings(result.words, "word");
      const missingWords = wantWords && result.text && !words?.length;
      return {
        text: result.text, segments, words,
        language: /^[a-z]{2}$/.test(result.language) ? result.language : undefined,
        durationInSeconds: Number.isFinite(result.duration) && result.duration > 0
          ? result.duration : undefined,
        warnings: missingWords ? [{
          type: "unsupported",
          feature: "word timestamps",
          details: "The server returned text without word timings.",
        }] : [],
        response: { timestamp, modelId: model },
      };
    },
  };
}
