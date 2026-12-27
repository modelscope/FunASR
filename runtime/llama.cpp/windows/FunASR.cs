// Build with the .NET Framework compiler. See README.md.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Runtime.CompilerServices.InternalsVisibleTo("TestStudio")]

internal static class Subtitles
{
    internal static readonly string Assets =
        Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "assets");
    internal static readonly string Sample = Path.Combine(Assets, "sample.wav");
    static readonly Encoding Utf8 = new UTF8Encoding(false, true);

    internal static bool Supports(string path)
    {
        return new[] { ".wav", ".mp3", ".flac" }.Contains(
            Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);
    }

    internal static string Recognize(string path)
    {
        if (!Supports(path)) throw new InvalidDataException();
        // Give the narrow-character CLI a generated relative name, never the
        // user's path. The working directory and File.Copy both use Unicode.
        string name = "input-" + Guid.NewGuid().ToString("N") +
            Path.GetExtension(path).ToLowerInvariant();
        string copy = Path.Combine(Assets, name);
        try
        {
            File.Copy(path, copy);
            var info = new ProcessStartInfo {
                FileName = Path.Combine(Assets, "llama-funasr-sensevoice.exe"),
                Arguments = "-m sensevoice-small-q8.gguf --vad fsmn-vad.gguf --srt -a " + name,
                WorkingDirectory = Assets,
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, StandardOutputEncoding = Utf8,
                RedirectStandardError = true
            };
            using (var engine = Process.Start(info))
            {
                engine.BeginErrorReadLine();
                string result = engine.StandardOutput.ReadToEnd();
                engine.WaitForExit();
                if (engine.ExitCode == unchecked((int)0xc0000135))
                    throw new DllNotFoundException();
                if (engine.ExitCode != 0) throw new InvalidDataException();
                if (String.IsNullOrWhiteSpace(result)) return "";
                if (!result.Contains(" --> ")) throw new InvalidDataException();
                return result.Replace("\r\n", "\n").Replace("\n", "\r\n");
            }
        }
        finally { File.Delete(copy); }
    }

    internal static void Save(string path, string srt)
    {
        if (!String.Equals(Path.GetExtension(path), ".srt", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException();
        string temp = Path.Combine(Path.GetDirectoryName(path), Path.GetRandomFileName());
        try
        {
            File.WriteAllText(temp, srt, Utf8);
            if (File.Exists(path)) File.Replace(temp, path, null);
            else File.Move(temp, path);
        }
        finally { File.Delete(temp); }
    }
}

internal sealed class Studio : Form
{
    readonly bool chinese = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "zh";
    readonly Button open, sample, copy, save;
    readonly Label status, source;
    readonly TextBox preview;
    bool busy;

    string T(string en, string zh) { return chinese ? zh : en; }

    Button ActionButton(string label, bool primary = false)
    {
        var b = new Button {
            Text = label, AutoSize = true, FlatStyle = FlatStyle.Flat,
            ForeColor = primary ? Color.White : ForeColor,
            BackColor = primary ? Color.FromArgb(0, 105, 92) : Color.White,
            Padding = new Padding(11, 5, 11, 5), Margin = new Padding(0, 0, 10, 0)
        };
        b.FlatAppearance.BorderColor = primary ? b.BackColor : Color.FromArgb(190, 205, 216);
        return b;
    }

    Label Caption(string text)
    {
        return new Label { Text = text, AutoSize = false, Dock = DockStyle.Fill,
            AutoEllipsis = true, UseMnemonic = false, TextAlign = ContentAlignment.MiddleLeft };
    }

    internal Studio()
    {
        Text = T("FunASR · Offline subtitles", "FunASR · 离线字幕");
        Font = new Font("Segoe UI", 10);
        BackColor = Color.FromArgb(245, 248, 250);
        ForeColor = Color.FromArgb(22, 46, 67);
        StartPosition = FormStartPosition.CenterScreen;
        MinimumSize = new Size(630, 440);
        ClientSize = new Size(770, 530);
        AllowDrop = true;
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1,
            RowCount = 6, Padding = new Padding(25, 14, 25, 15) };
        foreach (int h in new[] { 47, 38, 57, 33, 0, 40 })
            layout.RowStyles.Add(h == 0 ? new RowStyle(SizeType.Percent, 100)
                : new RowStyle(SizeType.Absolute, h));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        var title = Caption(T("Offline subtitles", "离线字幕"));
        title.Font = new Font(Font.FontFamily, 19, FontStyle.Bold);
        layout.Controls.Add(title);
        layout.Controls.Add(Caption(T("Drop one WAV, MP3 or FLAC here. Audio stays on this PC.",
            "拖入一个 WAV、MP3 或 FLAC 文件。音频只在本机处理。")));
        open = ActionButton(T("Open audio…", "打开音频…"), true);
        sample = ActionButton(T("Try sample", "试用样例"));
        copy = ActionButton(T("Copy text", "复制文本"));
        save = ActionButton(T("Save SRT…", "保存字幕…"));
        var actions = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false };
        actions.Controls.AddRange(new Control[] { open, sample, copy, save });
        layout.Controls.Add(actions);
        source = Caption("");
        layout.Controls.Add(source);
        preview = new TextBox { Multiline = true, ReadOnly = true, BackColor = Color.White,
            ScrollBars = ScrollBars.Vertical, Dock = DockStyle.Fill, Font = new Font("Segoe UI", 12),
            AccessibleName = T("Subtitle preview", "字幕预览") };
        layout.Controls.Add(preview);
        status = Caption("");
        layout.Controls.Add(status);
        Controls.Add(layout);
        SetBusy(false);

        open.Click += async delegate {
            using (var dialog = new OpenFileDialog { Filter = "WAV, MP3, FLAC|*.wav;*.mp3;*.flac" })
                if (dialog.ShowDialog(this) == DialogResult.OK) await Transcribe(dialog.FileName);
        };
        sample.Click += async delegate { await Transcribe(Subtitles.Sample); };
        DragEnter += delegate(object sender, DragEventArgs e) {
            e.Effect = !busy && e.Data.GetDataPresent(DataFormats.FileDrop)
                ? DragDropEffects.Copy : DragDropEffects.None;
        };
        DragDrop += async delegate(object sender, DragEventArgs e) {
            var paths = e.Data.GetData(DataFormats.FileDrop) as string[];
            await OpenFiles(paths);
        };
        copy.Click += delegate {
            try
            {
                Clipboard.SetText(PlainText());
                status.Text = T("Transcript copied.", "已复制文本。");
            }
            catch (System.Runtime.InteropServices.ExternalException)
            { status.Text = T("Clipboard busy. Try again.", "剪贴板忙，请重试。"); }
        };
        save.Click += delegate {
            using (var dialog = new SaveFileDialog { Filter = "SubRip|*.srt",
                FileName = Path.ChangeExtension(source.Text, "srt"), OverwritePrompt = true })
            {
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                try
                {
                    SaveTo(dialog.FileName);
                    status.Text = T("Saved to ", "已保存到 ") + dialog.FileName;
                }
                catch (Exception)
                { status.Text = T("Choose a writable .srt file.", "请选择可写入的 .srt 文件。"); }
            }
        };
        FormClosing += delegate(object sender, FormClosingEventArgs e) {
            if (!busy) return;
            e.Cancel = true;
            status.Text = T("Wait for transcription to finish before closing.", "请等待转写完成后关闭。");
        };
    }

    void SetBusy(bool value)
    {
        busy = value;
        open.Enabled = sample.Enabled = !busy;
        copy.Enabled = save.Enabled = !busy && preview.TextLength > 0;
    }

    internal string PlainText()
    {
        return String.Join(Environment.NewLine, preview.Text.Split(
            new[] { "\r\n\r\n" }, StringSplitOptions.RemoveEmptyEntries)
            .Select(cue => String.Join("\r\n", cue.Trim().Split(
                new[] { "\r\n" }, StringSplitOptions.None).Skip(2))));
    }

    internal void SaveTo(string path) { Subtitles.Save(path, preview.Text); }

    internal Task<bool> OpenFiles(string[] files)
    {
        if (files != null && files.Length == 1) return Transcribe(files[0]);
        status.Text = T("Open one audio file at a time.", "请一次只打开一个音频文件。");
        return Task.FromResult(false);
    }

    async Task<bool> Transcribe(string file)
    {
        if (busy) return false;
        SetBusy(true);
        try
        {
            status.Text = T("Transcribing locally… ", "本地转写中… ") + Path.GetFileName(file);
            string result = await Task.Run(() => Subtitles.Recognize(file));
            if (result.Length == 0)
            {
                status.Text = T("No speech detected. Try another recording.", "没有检测到语音，请更换录音。");
                return false;
            }
            source.Text = Path.GetFileName(file);
            preview.Text = result;
            status.Text = "SenseVoiceSmall   /   CPU   /   " + T("Ready", "转写完成");
            return true;
        }
        catch (DllNotFoundException)
        {
            status.Text = T("Missing runtime. See README.md for the Visual C++ x64 installer.",
                "缺少运行库。请按 README.md 中的说明安装 Visual C++ x64 运行库。");
            return false;
        }
        catch (Exception)
        {
            status.Text = T("Check your audio and extract the entire ZIP to a writable folder.",
                "请检查音频文件，并将整个压缩包解压到可写文件夹。");
            return false;
        }
        finally { SetBusy(false); }
    }

    [STAThread]
    static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        var window = new Studio();
        window.Shown += async delegate {
            await window.OpenFiles(args.Length == 0 ? new[] { Subtitles.Sample } : args);
        };
        Application.Run(window);
    }
}
