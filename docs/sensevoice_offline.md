# Download SenseVoice Offline

<span id="offline-download" style="scroll-margin-top:90px"></span>**[Download the ZIP (245 MB)](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip)** · [SHA-256 checksum](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip.sha256)

[Watch the 24-second silent demo](https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.mp4) · Transcribe offline, save an SRT and reopen it. We cut 6.44 seconds of model loading time.

<video id="offline-demo" controls muted playsinline preload="none"
       aria-label="Transcribe offline, save an SRT and reopen it in SenseVoice"
       src="https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.mp4"
       poster="https://www.funasr.com/downloads/sensevoice/1a8d6c268544/transcribe-and-save.png"
       style="display:block;width:100%;aspect-ratio:16/9;border-radius:12px;scroll-margin-top:90px"></video>

[Edit the 9-second sample](https://funaudiollm-sensevoice-web.static.hf.space/?demo=video) · [Open your subtitles](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit) · [SenseVoice source](https://github.com/QwenAudio/SenseVoice/tree/main/web/portable)

Both editors run in your browser without uploading your files or downloading a model.

Download once, then transcribe recordings and save subtitles offline. The ZIP includes the model and a sample recording. Your files stay on your device. All you need is a recent desktop browser with WebAssembly SIMD support. No Python or server setup is required.

If the download stops, keep the partial ZIP, select **Resume** in your browser’s downloads if available, then verify the completed file against the SHA-256 checksum.

## Try the sample offline

1. Extract the entire ZIP. Keep `data` and `assets` next to `index.html`.
2. Disconnect from the internet and open `SenseVoice-Offline/index.html` in your browser. Use **中文** or **English** to switch languages.
3. Select **Transcribe sample**. The first run loads the model from disk. You should see this Mandarin transcript.

```text
我想问我在滨海新区有房。
```

If the model fails to load, extract the ZIP again and open the page from the extracted folder. A ZIP preview cannot load the model.

## Turn a recording into subtitles

Select **Choose file**, pick a WAV or MP3, then select **Transcribe**. Recordings can be **0.25 seconds to 5 minutes** long and up to **32 MB**. Other audio and video formats depend on your browser’s codecs.

Review the text and timing, then select **Save SRT**, **Save VTT** or **Save TXT** before changing files or closing the tab.

## Edit a saved SRT or WebVTT

Select **Edit an existing SRT or VTT** and **Open subtitles**. Use plain UTF-8 subtitles without styling, up to 1 MB and 2,000 cues. To check the timing against your recording, select **Add media**. Playback needs no transcription, so the duration and size limits above do not apply.

Select **Edit text**, make corrections and choose **Apply edits**. **Save SRT** or **Save VTT** writes a new file with `-edited` in its name.

## Browser support and other options

We tested the local `file://` page offline in Chrome and Chromium on Linux. We have not tested it on macOS or Windows.

- [Open SenseVoice Web online](https://funaudiollm-sensevoice-web.static.hf.space/) to try it without extracting a ZIP. The browser downloads the model for transcription.
- [Get the Windows 10/11 x64 app](https://www.funasr.com/en/deploy/llama-cpp.html#windows-subtitles) to run `FunASR.exe`.
