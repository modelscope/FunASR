import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from examples.subtitle.concat_project import create_project, read_captions, video_settings


class ConcatProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "clip.srt"

    def read(self, source):
        self.path.write_bytes(source.encode("utf-8"))
        return read_captions(self.path)

    def test_bom_crlf_multiline_and_no_final_newline(self):
        actual = self.read(
            "\ufeff1\r\n00:00:00,400 --> 00:00:01,540\r\n你好\r\nWorld\r\n\r\n"
            "2\r\n01:02:03,004 --> 01:02:04,000\r\n2"
        )
        self.assertEqual(
            actual,
            [
                {"start": 0.4, "end": 1.54, "text": "你好\nWorld"},
                {"start": 3723.004, "end": 3724.0, "text": "2"},
            ],
        )

    def test_empty_file(self):
        with self.assertRaisesRegex(ValueError, "clip.srt.*no subtitles"):
            self.read("\ufeff \r\n")

    def test_bad_later_cue_is_reported(self):
        first = "1\n00:00:00,000 --> 00:00:01,000\nHello\n"
        timing = "00:00:01,000 --> 00:00:02,000"
        for second, error in [
            (f"3\n{timing}\nNext", "sequence number"),
            ("2\n00:60:00,000 --> 01:00:01,000\nNext", "timing"),
            ("2\n00:00:01,000 --> 00:00:60,000\nNext", "timing"),
            ("2\n00:00:01,000 --> 00:00:02,0\nNext", "timing"),
            ("2\n00:00:02,000 --> 00:00:01,000\nNext", "end after"),
            ("2\n00:00:02,000 --> 00:00:02,000\nNext", "end after"),
            (f"2\n{timing}\n   ", "no text"),
        ]:
            with self.subTest(second=second):
                with self.assertRaisesRegex(ValueError, f"clip.srt cue 2.*{error}"):
                    self.read(first + "\n" + second)

    def test_missing_separator(self):
        with self.assertRaisesRegex(ValueError, "cue 1.*blank line"):
            self.read(
                "1\n00:00:00,000 --> 00:00:01,000\nOne\n" "2\n00:00:01,000 --> 00:00:02,000\nTwo\n"
            )

    @patch("examples.subtitle.concat_project.subprocess")
    def test_existing_project_is_untouched(self, tools):
        self.path.touch()
        with self.assertRaises(FileExistsError):
            create_project(self.path, self.path.parent)
        self.assertEqual(tools.mock_calls, [])

    @patch("examples.subtitle.concat_project.subprocess")
    def test_audio_only_skips_editor(self, tools):
        self.path.touch()
        tools.check_output.return_value = '{"streams": []}'
        with self.assertRaisesRegex(ValueError, "No video track"):
            create_project(self.path, self.path.parent / "Project")
        tools.run.assert_not_called()
        tools.Popen.assert_not_called()

    @patch("examples.subtitle.concat_project.subprocess")
    def test_import_and_save_only_on_success(self, tools):
        video = self.path.with_name("demo clip.mp4")
        video.touch()
        project = self.path.with_name("My project")
        cues = self.read("1\n00:00:00,200 --> 00:00:01,000\n你好\n")
        stream = dict(width=1080, height=1920, avg_frame_rate="30000/1001")
        tools.check_output.return_value = json.dumps({"streams": [stream]})
        imported = {"createdId": "m", "timeline": {"tracks": [{"id": "v"}]}}
        process = tools.Popen.return_value.__enter__.return_value
        process.returncode = 0
        for fail in (False, True):
            with self.subTest(fail=fail):
                result = {"isError": True, "content": [{"text": "bad cue"}]} if fail else {}
                replies = [{}, {}, {"structuredContent": imported}, {}, result, {}]
                process.stdin = io.StringIO()
                process.stdout = iter(
                    ["{}"]
                    + [json.dumps({"id": i, "result": reply}) for i, reply in enumerate(replies, 1)]
                )
                error = self.assertRaisesRegex(RuntimeError, "bad cue") if fail else nullcontext()
                with error, redirect_stdout(io.StringIO()):
                    create_project(video, project, self.path)
                tools.run.assert_not_called()
                self.assertEqual(tools.Popen.call_args.args[0], ["concat", "--mcp", "headless"])
                messages = map(json.loads, process.stdin.getvalue().splitlines())
                calls = [m["params"] for m in messages if m["method"] == "tools/call"]
                names = ["project_create", "media_import", "clip_add", "captions_add"]
                expected = names if fail else names + ["project_save"]
                self.assertEqual([c["name"] for c in calls], expected)
                args = [c["arguments"] for c in calls]
                settings = dict(width=1080, height=1920, rateNum=30000, rateDen=1001)
                self.assertEqual(args[0]["video"], settings)
                self.assertEqual(args[1]["file"], str(video.resolve()))
                clip = dict(path=str(project.resolve()), start=0, mediaId="m", trackId="v")
                self.assertEqual(args[2], clip)
                self.assertEqual(args[3]["captions"], cues)

    @patch("examples.subtitle.concat_project.subprocess")
    def test_phone_video_and_unknown_average_rate(self, tools):
        stream = dict(
            width=1920,
            height=1080,
            avg_frame_rate="0/0",
            r_frame_rate="25/1",
            side_data_list=[{"rotation": -90}],
        )
        tools.check_output.return_value = json.dumps({"streams": [stream]})
        self.assertEqual(
            video_settings("phone.mp4"), dict(width=1080, height=1920, rateNum=25, rateDen=1)
        )
        del stream["r_frame_rate"]
        tools.check_output.return_value = json.dumps({"streams": [stream]})
        with self.assertRaisesRegex(ValueError, "frame rate"):
            video_settings("phone.mp4")

    @patch("examples.subtitle.concat_project.subprocess")
    def test_transcribe_before_starting_editor(self, tools):
        media = self.path.with_name("我的 录像.mp4")
        media.touch()
        stream = dict(width=800, height=450, avg_frame_rate="25/1")
        tools.check_output.return_value = json.dumps({"streams": [stream]})

        def transcribe(args, *, check):
            self.assertTrue(check)
            self.assertEqual(
                args[:-1],
                [
                    "funasr",
                    str(media.resolve()),
                    "--model",
                    "sensevoice",
                    "--device",
                    "cpu",
                    "-f",
                    "srt",
                    "-o",
                ],
            )
            tools.Popen.assert_not_called()
            (Path(args[-1]) / media.with_suffix(".srt").name).write_text("", encoding="utf-8")

        tools.run.side_effect = transcribe
        with self.assertRaisesRegex(ValueError, "no subtitles"):
            create_project(media, self.path.with_name("draft"))
        tools.Popen.assert_not_called()
        self.assertFalse(Path(tools.run.call_args.args[0][-1]).exists())
