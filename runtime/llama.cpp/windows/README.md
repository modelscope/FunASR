# FunASR · Offline subtitles for Windows x64

1. Extract the entire ZIP into a writable folder. Keep the `assets` folder next to `FunASR.exe`.
2. Open **FunASR.exe**. The bundled Mandarin clip should produce “我想问我在滨海新区有房。” with timestamps.
3. Drag in one WAV, MP3 or FLAC file, or select **Open audio**. Choose **Copy text** for a transcript or **Save SRT** for subtitles. You can also drop a file onto the executable.

The app uses your CPU and includes SenseVoiceSmall Q8 and FSMN-VAD. No Python, GPU, account or model download is needed to transcribe. The launcher and engine process the recording locally. The launcher temporarily copies audio into `assets` to handle Unicode filenames and deletes the copy when recognition finishes. If the process is forcibly stopped, remove leftover `input-*` files there. Allow space for one copy of your audio. A failed run keeps the previous preview and filename.

Use Windows 10 or 11 x64 with .NET Framework 4.8. If the engine cannot start or Windows reports missing VC runtime DLLs, install the [Microsoft Visual C++ x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) from Microsoft. The launcher is unsigned. Check the ZIP's SHA-256 against the official release before opening it. Follow your organization's software policy.

## Windows 离线字幕

1. 将整个 ZIP 解压到可写文件夹，保留与 `FunASR.exe` 同级的 `assets` 目录。
2. 双击 **FunASR.exe**，样例应显示“我想问我在滨海新区有房。”和时间戳。
3. 拖入一个 WAV、MP3 或 FLAC 文件，或选择**打开音频**。可以复制纯文本或另存为 SRT 字幕，也可以把文件直接拖到程序图标上。

使用 Windows 10 或 11 x64 和 .NET Framework 4.8。无需 Python、显卡或账号。若引擎启动失败或系统提示缺少运行库，请从微软安装 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。启动程序未签名，使用前请对照官方发布页核对 ZIP 的 SHA-256，并遵守所在组织的软件使用规定。

音频在本机处理。程序会在 `assets` 下临时复制一份音频以支持中文路径，结束后删除副本。强行结束进程后，可手动清理其中残留的 `input-*` 文件。识别失败时保留上一次成功的文件名和预览。

## Build from source

From the [FunASR repository](https://github.com/modelscope/FunASR) root, run the following in PowerShell with Python 3.10+ and .NET Framework 4.8 installed. Packaging needs network access on the first run. The builder checks each upstream download against a fixed SHA-256.

```powershell
$src = 'runtime/llama.cpp/windows'
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
& $csc /nologo /codepage:65001 /target:winexe /platform:x64 /out:FunASR.exe "$src/FunASR.cs"
if ($LASTEXITCODE) { throw 'Launcher build failed' }
python "$src/package.py" --source . --launcher FunASR.exe --cache downloads --output FunASR-windows-x64.zip
```

See `LICENSE`, `MODEL_LICENSE` and `THIRD_PARTY.txt` in the archive for component credits and terms.
