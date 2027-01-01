// Node 18+, Playwright (Chromium) and ws. Runs on loopback without model weights or microphone access.
const assert = require("node:assert/strict");
const { once } = require("node:events");
const fs = require("node:fs/promises");
const path = require("node:path");
const { test } = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");
const { WebSocketServer } = require("ws");

function silence() {
  const wav = Buffer.alloc(44 + 3200);
  wav.write("RIFF");
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(16000, 24);
  wav.writeUInt32LE(32000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(3200, 40);
  return { name: "a & <b>file</b>.wav", mimeType: "audio/wav", buffer: wav };
}

test("WebSocket browser client", {timeout: 45000}, async t => {
  const browser = await chromium.launch({ executablePath: process.env.BROWSER_BIN });
  t.after(() => browser.close());
  const server = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  t.after(() => {
    for (const ws of server.clients) ws.terminate();
    server.close();
  });
  await once(server, "listening");
  const url = "ws://127.0.0.1:" + server.address().port;
  const page = await browser.newPage({locale: "en-US"});
  const errors = [], sessions = [];
  page.setDefaultTimeout(4000);
  page.on("pageerror", e => errors.push(String(e)));
  await page.route(/^https?:/, route => {
    errors.push(route.request().url());
    return route.abort();
  });
  await page.goto(pathToFileURL(path.join(__dirname, "../examples/industrial_data_pretraining/fun_asr_nano/client_mic.html")).href);
  await page.fill("#serverUrl", url);
  let mode;
  const sentence = {start: 0, end: 100, text: "A & <b>字</b>\n--> B", spk: 2};
  const final = {is_final: true, duration_ms: 100, sentences: [sentence]};
  server.on("connection", ws => {
    const session = {mode, log: [], audio: [], send: data => ws.send(JSON.stringify(data))};
    sessions.push(session);
    ws.on("message", (data, binary) => {
      const cmd = binary ? data.length : data.toString();
      session.log.push(cmd);
      if (binary) session.audio.push(data);
      if (session.mode === "hold") return;
      if (cmd === "START") {
        session.send(session.mode === "early" ? final : {event: "started"});
      } else if (binary) {
        session.send({is_final: false, duration_ms: 100, sentences: [], partial: "<b>draft</b>", partial_start_ms: 0});
      } else if (cmd.startsWith("HOTWORDS:")) {
        session.send({event: "hotwords_set"});
      } else if (cmd.startsWith("LANGUAGE:")) {
        session.send({event: "language_set"});
      } else if (cmd === "STOP") {
        switch (session.mode) {
          case "closed": return ws.close();
          case "stopped": return session.send({event: "stopped"});
          case "invalid": return session.send({...final, duration_ms: 99});
          case "conflict": return session.send({...final, sentences: [{...sentence, start_ms: 20}]});
          case "malformed": return ws.send("{");
          case "empty": return session.send({...final, sentences: []});
          case "incomplete": return session.send({...final, failed_segments: [
            {start_ms: 0, end_ms: 100, used_partial: true},
          ]});
          case "missing": return session.send({...final, sentences: [], failed_segments: [
            {start_ms: 5, end_ms: 95, used_partial: false},
          ]});
          case "badFailures": return session.send({...final, failed_segments: null});
          case "retry": return session.send({...final, failed_segments: []});
          case "slow": return;
          default: session.send(final);
        }
      }
    });
  });

  const state = name => page.waitForSelector('#status[data-state="' + name + '"]');
  const last = () => sessions.at(-1);
  const locked = async () => assert.equal(await page.locator(".exports a[href]").count(), 0);
  async function download(type, name = "transcript") {
    const pending = page.waitForEvent("download");
    await page.click("#" + type);
    const d = await pending;
    assert.equal(d.suggestedFilename(), name + "." + type);
    return fs.readFile(await d.path(), "utf8");
  }
  async function start(scenario) {
    mode = scenario;
    await page.click("#sendFile");
  }

  await t.test("offline sample, locale and narrow screens", async () => {
    await locked();
    await page.click("#locale");
    await page.click("#sample");
    assert.equal(await page.textContent("#status"), "离线示例");
    assert.equal(JSON.parse(await download("json", "sample")).sentence_info.length, 3);
    for (const width of [320, 390, 768, 1100]) {
      await page.setViewportSize({width, height: 800});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    await page.click("#locale");
    assert.equal(await page.textContent("#status"), "Offline sample");
    await page.setInputFiles("#fileInput", silence());
    assert.equal(await page.textContent("#fileName"), silence().name);
    assert.equal(sessions.length, 0);
  });

  await t.test("captions window shows the sample without connecting or sharing setup", async () => {
    const count = sessions.length;
    assert.equal(await page.locator("#project").count(), 1);
    const opened = page.waitForEvent("popup", {timeout: 4000});
    await page.focus("#project");
    await page.keyboard.press("Enter");
    const screen = await opened;
    screen.setDefaultTimeout(4000);
    screen.on("pageerror", e => errors.push(String(e)));
    const caption = screen.locator("#caption");
    assert.equal(await screen.title(), "Fun-ASR Captions");
    assert.equal(await screen.evaluate(() => window.opener === null), true);
    assert.equal(await screen.locator("body").textContent(), "欢迎参加今天的会议。");
    assert.equal(await screen.locator("input, a, button, script, iframe, audio").count(), 0);
    await page.check("#green");
    assert.equal(await screen.evaluate(() => getComputedStyle(document.body).backgroundColor), "rgb(0, 255, 0)");
    await page.click("#blank");
    assert.equal(await caption.textContent(), "");
    await page.click("#locale");
    assert.equal(await page.textContent("#blank"), "恢复显示");
    await page.click("#blank");
    await screen.waitForFunction(() => document.body.textContent === "Can we start with the demo?", null, {timeout: 6000});
    await page.click("#locale");
    assert.equal(JSON.parse(await download("json", "sample")).sentence_info.length, 3);
    assert.equal(sessions.length, count);
    await screen.close();
    await page.waitForFunction(() => document.getElementById("project").textContent === "Open captions");
    assert.ok(await page.isHidden("#blank"));
  });

  await t.test("a blocked popup preserves downloads and needs no second socket", async () => {
    const count = sessions.length;
    await page.evaluate(() => {
      const open = window.open;
      window.open = () => { window.open = open; return null; };
    });
    await page.click("#project");
    assert.match(await page.textContent("#projectNote"), /Allow pop-ups/);
    assert.equal(await page.textContent("#status"), "Offline sample");
    assert.equal(sessions.length, count);
  });

  await t.test("only the latest sentence projects, drafts require opt-in and blanking sticks", async () => {
    await start("slow");
    await page.waitForSelector(".partial");
    const opened = page.waitForEvent("popup", {timeout: 4000});
    await page.click("#project");
    const screen = await opened;
    screen.setDefaultTimeout(4000);
    const text = () => screen.locator("body").textContent();
    assert.equal(await text(), "");
    const shown = {is_final: false, duration_ms: 100, sentences: [
      {...sentence, text: "earlier private line"}, {...sentence, text: "Only this <img src=x>"}
    ], partial: "<b>draft</b>"};
    last().send(shown);
    await screen.waitForFunction(() => document.body.textContent === "Only this <img src=x>");
    await page.check("#drafts");
    assert.equal(await text(), "<b>draft</b>");
    assert.equal(await screen.locator("b, img").count(), 0);
    await page.click("#blank");
    last().send(final);
    await state("final");
    assert.equal(await text(), "");
    await page.click("#blank");
    assert.equal(await text(), "A & <b>字</b> --> B");
    assert.deepEqual(JSON.parse(await download("json")), {sentence_info: [sentence]});
    await start("slow");
    await page.waitForSelector(".partial");
    assert.equal(await text(), "");
    assert.equal(await page.isChecked("#drafts"), false);
    await page.check("#drafts");
    assert.equal(await text(), "");
    await page.click("#blank");
    assert.equal(await text(), "<b>draft</b>");
    await page.click("#cancel");
    await state("error");
    assert.equal(await text(), "");
    await locked();
    await Promise.all([screen.waitForEvent("close"), page.click("#project")]);
  });

  await t.test("no audio before acknowledgement, cancel and retry", async () => {
    await start("hold");
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Connecting…");
    await page.waitForTimeout(200);
    assert.deepEqual(last().log, ["START"]);
    await locked();
    await page.click("#cancel");
    await state("error");
  });

  await t.test("final after two seconds replaces partial and unlocks downloads", async () => {
    await page.setInputFiles("#hotwordFile", {name: "words.txt", mimeType: "text/plain", buffer: Buffer.from("Alice\nBob\n")});
    await page.selectOption("#langSelect", "English");
    await start("slow");
    await page.waitForSelector(".partial");
    await page.waitForTimeout(2300);
    assert.equal(await page.textContent("#status"), "Waiting for final…");
    assert.equal(await page.textContent(".partial p"), "<b>draft</b>");
    assert.equal(await page.locator("#resultBox b").count(), 0);
    assert.deepEqual(last().log, ["START", "HOTWORDS:Alice,Bob", "LANGUAGE:English", 3200, "STOP"]);
    await locked();
    last().send(final);
    await state("final");
    assert.equal(await page.textContent(".cue p"), sentence.text);
    assert.equal(await page.locator(".partial, #resultBox b").count(), 0);
    assert.equal(await download("srt"), "1\n00:00:00,000 --> 00:00:00,100\nA & <b>字</b> → B\n\n");
    assert.equal(await download("vtt"), "WEBVTT\n\n00:00:00.000 --> 00:00:00.100\nA &amp; &lt;b&gt;字&lt;/b&gt; --&gt; B\n\n");
    assert.deepEqual(JSON.parse(await download("json")), {sentence_info: [sentence]});
    await page.uncheck("#showSpk");
    assert.equal(await page.isVisible(".speaker"), false);
    assert.ok(!("spk" in JSON.parse(await download("json")).sentence_info[0]));
    await page.click("#clearWords");
    await page.selectOption("#langSelect", "");
  });

  await t.test("incomplete final stays reviewable but only a successful retry can export", async () => {
    await start("incomplete");
    await page.waitForSelector('#status:is([data-state="error"], [data-state="final"])');
    await locked();
    assert.equal(await page.textContent(".cue p"), sentence.text);
    assert.match(await page.textContent("#hint"), /0-100 ms.*preview/i);
    await page.click("#locale");
    assert.match(await page.textContent("#hint"), /初稿/);
    await page.click("#locale");
    await page.check("#showSpk");
    await locked();
    await start("retry");
    await state("final");
    assert.deepEqual(JSON.parse(await download("json")), {sentence_info: [sentence]});
    assert.doesNotMatch(await page.textContent("#hint"), /preview/i);
  });

  await t.test("a failed interval without text is not silence", async () => {
    await start("missing");
    await page.waitForSelector('#status:is([data-state="error"], [data-state="final"])');
    await locked();
    assert.match(await page.textContent("#hint"), /5-95 ms.*no transcript/i);
    assert.equal(await page.textContent("#resultBox"), "");
  });

  for (const scenario of ["early", "closed", "stopped", "invalid", "conflict", "malformed", "badFailures"]) {
    await t.test(scenario + " cannot publish a transcript", async () => {
      await start(scenario);
      await state("error");
      await locked();
      assert.equal(last().mode, scenario);
      if (scenario === "early") assert.deepEqual(last().log, ["START"]);
    });
  }

  await t.test("a valid empty final stays distinct from failure", async () => {
    await start("empty");
    await state("final");
    assert.equal(await download("srt"), "");
    assert.equal(await download("vtt"), "WEBVTT\n\n");
    assert.deepEqual(JSON.parse(await download("json")), {sentence_info: []});
  });
  await t.test("preview and upload use the same mono samples without losing the right side", async () => {
    const stereo = silence();
    const wav = stereo.buffer;
    wav.writeUInt16LE(2, 22);
    wav.writeUInt32LE(64000, 28);
    wav.writeUInt16LE(4, 32);
    for (let offset = 44; offset < wav.length; offset += 8) {
      wav.writeInt16LE(0, offset);
      wav.writeInt16LE(3111, offset + 2);
      wav.writeInt16LE(-1000, offset + 4);
      wav.writeInt16LE(2001, offset + 6);
    }
    await page.setInputFiles("#fileInput", stereo);
    assert.equal(await page.locator("#channel").count(), 1, "Choose the channel before sending");
    assert.equal(await page.inputValue("#channel"), "1");
    for (const [channel, first, second] of [["1", 0, -1000], ["2", 3111, 2001], ["mix", 1556, 501]]) {
      await page.selectOption("#channel", channel);
      assert.ok(await page.isHidden("#player"));
      const count = sessions.length;
      await page.click("#preview");
      await page.waitForSelector("#player");
      const pending = page.waitForEvent("download");
      await page.click("#saveWav");
      const saved = await fs.readFile(await (await pending).path());
      assert.equal(sessions.length, count);
      assert.equal(saved.toString("ascii", 0, 4), "RIFF");
      assert.equal(saved.readUInt16LE(22), 1);
      assert.equal(saved.readUInt32LE(24), 16000);
      assert.equal(saved.readUInt16LE(34), 16);
      const expected = Buffer.alloc(1600);
      for (let i = 0; i < expected.length; i += 4) {
        expected.writeInt16LE(first, i);
        expected.writeInt16LE(second, i + 2);
      }
      assert.deepEqual(saved.subarray(44), expected);
      await start("channels");
      await state("final");
      assert.deepEqual(Buffer.concat(last().audio), expected);
    }
    await page.setInputFiles("#fileInput", silence());
    assert.equal(await page.inputValue("#channel"), "1");
    assert.equal(await page.getAttribute("#saveWav", "href"), null);
  });

  await t.test("missing channel blocks preview and upload before opening a socket", async () => {
    const count = sessions.length;
    await page.setInputFiles("#fileInput", silence());
    await page.selectOption("#channel", "2");
    await page.click("#preview");
    await page.waitForSelector("#previewInfo:not(:empty)");
    await page.waitForFunction(() => !document.querySelector("#preview").disabled);
    assert.ok(await page.isHidden("#player"));
    assert.equal(await page.getAttribute("#saveWav", "href"), null);
    await start("missing");
    await state("error");
    assert.equal(sessions.length, count);
    await page.selectOption("#channel", "1");
  });

  await t.test("local preview preserves existing captions and cancellation cannot expose a stale channel", async () => {
    await page.click("#sample");
    const original = await download("srt", "sample");
    const count = sessions.length;
    await page.setInputFiles("#fileInput", silence());
    await page.evaluate(() => {
      const fn = File.prototype.arrayBuffer;
      File.prototype.arrayBuffer = function () {
        File.prototype.arrayBuffer = fn;
        return new Promise(resolve => { window.resumeRead = () => resolve(fn.call(this)); });
      };
    });
    await page.click("#preview");
    await page.waitForFunction(() => window.resumeRead);
    await page.click("#cancel");
    await page.selectOption("#channel", "2");
    await page.evaluate(() => window.resumeRead());
    await page.click("#preview");
    await page.waitForFunction(() => !document.querySelector("#preview").disabled);
    assert.ok(await page.isHidden("#player"));
    assert.equal(await page.getAttribute("#saveWav", "href"), null);
    assert.equal(sessions.length, count);
    assert.equal(await download("srt", "sample"), original);
    await page.selectOption("#channel", "1");
  });

  await t.test("simulated capture releases a late stream and stops before export", async () => {
    await page.evaluate(() => {
      // No device access. Deliver the permission response and PCM callback explicitly.
      const track = {stop: () => window.stops++};
      const stream = {getTracks: () => [track], getAudioTracks: () => [track]};
      window.stops = 0;
      Object.defineProperty(navigator, "mediaDevices", {configurable: true, value: {
        getUserMedia: () => new Promise(resolve => { window.grant = () => resolve(stream); })
      }});
      window.AudioContext = class {
        sampleRate = 16000;
        resume() {}
        close() { return Promise.resolve(); }
        createMediaStreamSource() { return {connect() {}}; }
        createScriptProcessor() { return window.processor = {connect() {}, disconnect() {}}; }
      };
    });
    mode = "mic";
    await page.click("#btnMic");
    await page.waitForFunction(() => window.grant);
    await page.click("#cancel");
    await page.evaluate(() => { window.grant(); window.grant = null; });
    await page.waitForFunction(() => window.stops === 1);
    assert.deepEqual(last().log, ["START"]);
    await page.click("#btnMic");
    await page.waitForFunction(() => window.grant);
    await page.evaluate(() => window.grant());
    await page.waitForSelector("#btnStop");
    await page.evaluate(() => window.processor.onaudioprocess({
      inputBuffer: {getChannelData: () => new Float32Array(1600)}
    }));
    await page.click("#btnStop");
    await state("final");
    assert.equal(await page.evaluate(() => window.stops), 2);
    assert.deepEqual(last().log, ["START", 3200, "STOP"]);
    await page.reload();
    await page.fill("#serverUrl", url);
    await page.setInputFiles("#fileInput", silence());
  });
  await t.test("timeout while waiting for final", async () => {
    await page.clock.install();
    await start("slow");
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Waiting for final…");
    await page.clock.fastForward(61000);
    await state("error");
    assert.match(await page.textContent("#status"), /Timed out/);
    await locked();
  });
  assert.deepEqual(errors, []);
});
