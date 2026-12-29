import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import { buffer } from "node:stream/consumers";
import test from "node:test";
import { funasrTranscription } from "../examples/openai_api/funasr-transcription.mjs";

const clip = { audio: new Uint8Array([0, 128, 255]), mediaType: "audio/wav" };

async function endpoint(t, body, status = 200) {
  const requests = [];
  const server = createServer(async (req, res) => {
    requests.push({ url: req.url, method: req.method, headers: req.headers, body: await buffer(req) });
    if (status === 307 && requests.length === 1) res.setHeader("Location", "/other");
    res.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(body));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise(resolve => server.close(resolve)));
  const baseURL = `http://127.0.0.1:${server.address().port}/v1/`;
  return { model: funasrTranscription({ baseURL }), requests };
}

test("sends multipart audio and reads native FunASR timings without Whisper statistics", async t => {
  const { model, requests } = await endpoint(t, {
    text: "好", duration: 2, language: "zh",
    segments: [{ id: 0, text: "好", start: 0.1, end: 1.5 }],
    words: [{ word: "好", start: 0.32, end: 0.76 }],
  });
  const result = await model.doGenerate({ ...clip, timestampGranularities: ["word"] });
  const [req] = requests;
  assert.equal(req.method, "POST");
  assert.equal(req.url, "/v1/audio/transcriptions");
  const form = await new Response(req.body, { headers: req.headers }).formData();
  assert.equal(form.get("model"), "sensevoice");
  assert.equal(form.get("response_format"), "verbose_json");
  assert.deepEqual(form.getAll("timestamp_granularities[]").sort(), ["segment", "word"]);
  assert.deepEqual(new Uint8Array(await form.get("file").arrayBuffer()), clip.audio);
  assert.equal(result.text, "好");
  assert.equal(result.language, "zh");
  assert.equal(result.durationInSeconds, 2);
  assert.deepEqual(result.segments, [{ text: "好", startSecond: 0.1, endSecond: 1.5 }]);
  assert.deepEqual(result.words, [{ text: "好", startSecond: 0.32, endSecond: 0.76 }]);
  assert.deepEqual(result.warnings, []);
});

test("keeps silence empty and unknown language unset", async t => {
  const { model } = await endpoint(t, { text: "", segments: [], duration: 2, language: "unknown" });
  const result = await model.doGenerate(clip);
  assert.equal(result.text, "");
  assert.equal(result.language, undefined);
  assert.deepEqual(result.segments, []);
});

test("warns when an older server only returns segments", async t => {
  const { model } = await endpoint(t, {
    text: "hi", duration: 1, segments: [{ text: "hi", start: 0, end: 1 }],
  });
  const result = await model.doGenerate({ ...clip, timestampGranularities: ["word"] });
  assert.equal(result.segments.length, 1);
  assert.equal(result.words, undefined);
  assert.equal(result.warnings.length, 1);
});

test("rejects reversed timestamps", async t => {
  const { model } = await endpoint(t, {
    text: "hi", duration: 2, segments: [{ text: "hi", start: 1.5, end: 0.4 }],
  });
  await assert.rejects(model.doGenerate(clip));
});

test("reports HTTP status without echoing server details", async t => {
  const { model } = await endpoint(t, { detail: "private transcript" }, 422);
  await assert.rejects(model.doGenerate(clip), error => {
    assert.match(error.message, /422/);
    assert.doesNotMatch(error.message, /private transcript/);
    return true;
  });
});

test("does not resend audio on redirect", async t => {
  const { model, requests } = await endpoint(t, {}, 307);
  await assert.rejects(model.doGenerate(clip));
  assert.equal(requests.length, 1);
});
