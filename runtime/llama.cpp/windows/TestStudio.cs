using System;
using System.Drawing;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class TestStudio
{
    static void Check(bool ok, string message)
    {
        if (!ok) throw new Exception(message);
        Console.WriteLine(message);
    }

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        int exitCode = 1;
        var studio = new Studio();
        studio.Shown += async delegate {
            try
            {
                Check(await studio.OpenFiles(new[] { Subtitles.Sample }), "Bundled sample");
                Check(studio.PlainText() == "我想问我在滨海新区有房。", "UTF-8 transcript");
                var dir = Directory.CreateDirectory(Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory, "录音 & captions")).FullName;
                string wav = Path.Combine(dir, "上海 01 & (A).WAV");
                string srt = Path.ChangeExtension(wav, "srt");
                File.Copy(Subtitles.Sample, wav);
                Check(await studio.OpenFiles(new[] { wav }), "Unicode filename and directory");
                studio.SaveTo(srt);
                var expected = "1\r\n00:00:00,770 --> 00:00:05,980\r\n我想问我在滨海新区有房。";
                string output = File.ReadAllText(srt, new UTF8Encoding(false, true));
                Check(output.Trim() == expected, "Cue number, timestamps and text");
                using (var screen = new Bitmap(studio.Width, studio.Height))
                {
                    studio.DrawToBitmap(screen, studio.ClientRectangle);
                    screen.Save(args[0], System.Drawing.Imaging.ImageFormat.Png);
                }
                bool rejected = false;
                try { studio.SaveTo(wav); }
                catch (InvalidDataException) { rejected = true; }
                Check(rejected, "Never save subtitles over audio");
                Check(!await studio.OpenFiles(new[] { wav, wav }), "Reject multiple inputs");
                string bad = Path.Combine(dir, "broken.wav");
                File.WriteAllText(bad, "no audio");
                Check(!await studio.OpenFiles(new[] { bad }), "Reject invalid WAV");
                Check(File.ReadAllText(srt) == output, "Existing captions untouched");
                studio.SaveTo(srt);
                Check(File.ReadAllText(srt) == output, "Previous preview retained on error");
                Check(Directory.GetFiles(Subtitles.Assets, "input-*").Length == 0,
                    "Temporary recordings removed");
                exitCode = 0;
            }
            catch (Exception error) { Console.Error.WriteLine(error); }
            finally { studio.Close(); }
        };
        Application.Run(studio);
        return exitCode;
    }
}
