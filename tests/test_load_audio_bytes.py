import base64
import importlib.util
import io
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load_utils_module():
    module_names = ["funasr", "funasr.download", "funasr.download.file"]
    previous = {name: sys.modules.get(name) for name in module_names}

    funasr_package = types.ModuleType("funasr")
    funasr_package.__path__ = []
    download_package = types.ModuleType("funasr.download")
    download_package.__path__ = []
    download_file = types.ModuleType("funasr.download.file")
    download_file.download_from_url = lambda url: url

    sys.modules["funasr"] = funasr_package
    sys.modules["funasr.download"] = download_package
    sys.modules["funasr.download.file"] = download_file
    try:
        spec = importlib.util.spec_from_file_location(
            "load_utils_audio_bytes_test", ROOT / "funasr/utils/load_utils.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


LOAD_UTILS = _load_utils_module()

# 80 ms, 16 kHz mono, generated without ID3 or Xing metadata by ffmpeg 6.1.1.
NO_ID3_MP3 = base64.b64decode(
    "//NIxAAa0LJcBVlIABsLTlpy05ZMsmWnLloB0Uy2BhEGUUDiEXzRhOvE88TrdOJY1lDSQMoYBCIAFBGIO4CYJgHAGBsEw2TtwUQIECBBBwnB8H8oGJTlA/wcOYgB/WDhzIA/wI7n+jhgHz+BDnfg+BAQBDB//B8H1QJghAAQSMFwa3j/mFYgGAQU1hUCfLMm//NIxBcg+gJkDZ2gADIa5vcxhhUcxwIo5huQh2CQ4GXugbI6BkioGWkgiPkQAyWIBoMXQsSBs0DYYRz/hlkMijHCghC3/kNFyi5SaHOHO//KJFSKmReJox//yKkVMi8XjEul1L//8mi8Yl0upF42EoS//Pf///XYuxb//41DPjII3hgHzBwACWYI5Npk2mcG//NIxBYiUm5MAZ6oABXAdm1MCaSE6GJWZaBm8zAWVAg8DDsXAAA46gGGABlEABoH+F1A6xxid//IwiAuAskT//HGWCcIIdJ///J84VCcOm5P///nDQuHTcvqNC5///+s3N1Ghos3N1Ghz//WD4gCIPiAIg////gwEQuQYFyiD4Eqijt1s/+gX9S2f8CFjqrn//NIxA8hCpaUAZqYAPlgf8AdQXUCtxZpIEW4sIuMgA7jJMuo+OAmyIkTLikklo/KxOF8qk+YIqSUtH8rE4ZlUvoGy6SqK/5cTPF9R8uLPUlUV0lf8vqPmizyaj6Cz1FdJVFdJX/6c+hPJz5wBpK2LsX/hgBmwwCYHDAJgcMKtVaq1VVMQU1FMy4xMDBVVVVV//NIxA0AAANIAcAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
)[:720]


def _sine_pcm(sample_rate, duration=0.1):
    sample_count = round(sample_rate * duration)
    times = np.arange(sample_count, dtype=np.float64) / sample_rate
    return np.round(np.sin(2 * np.pi * 440 * times) * 12000).astype(np.int16)


def _wav_bytes(samples, sample_rate):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return output.getvalue()


def _rifx_bytes(samples, sample_rate):
    big_endian_samples = samples.astype(">i2").tobytes()
    return (
        b"RIFX"
        + struct.pack(">I", 36 + len(big_endian_samples))
        + b"WAVEfmt "
        + struct.pack(">IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack(">I", len(big_endian_samples))
        + big_endian_samples
    )


def _free_format_mp3_bytes():
    data = bytearray(NO_ID3_MP3)
    for offset in (0, 144, 288, 432, 576):
        data[offset + 2] &= 0x0F
    return bytes(data)


def _adts_bytes(frame_count=3, frame_length=16):
    header = bytearray(b"\xff\xf1\x50\x80\x00\x1f\xfc")
    header[3] |= (frame_length >> 11) & 0x03
    header[4] = (frame_length >> 3) & 0xFF
    header[5] = ((frame_length & 0x07) << 5) | 0x1F
    return (bytes(header) + b"\x00" * (frame_length - 7)) * frame_count


class TestLoadAudioBytes(unittest.TestCase):
    @unittest.skipIf(LOAD_UTILS.torchaudio is None, "torchaudio is required")
    def test_soundfile_fallback_preserves_channel_layout(self):
        import soundfile as sf

        for rate in (8000, 16000):
            samples = np.zeros((rate // 10, 2), dtype=np.float32)
            samples[rate // 50, 0] = 0.75
            samples[rate * 7 // 100, 1] = -0.5
            for channels in (1, 2):
                with tempfile.TemporaryDirectory() as tmpdir:
                    wav_path = str(Path(tmpdir) / "impulses.wav")
                    sf.write(wav_path, samples[:, :channels], rate, subtype="PCM_16")
                    for reduce in (False, True):
                        with self.subTest(rate=rate, channels=channels, reduce=reduce):
                            with mock.patch.object(
                                sf, "read", side_effect=AssertionError("soundfile fallback")
                            ), mock.patch.object(
                                LOAD_UTILS, "_load_audio_ffmpeg", side_effect=AssertionError("ffmpeg")
                            ):
                                expected = LOAD_UTILS.load_audio_text_image_video(
                                    wav_path, fs=16000, reduce_channels=reduce
                                )
                            with mock.patch.object(
                                LOAD_UTILS.torchaudio, "load", side_effect=RuntimeError("fallback")
                            ), mock.patch.object(
                                LOAD_UTILS, "_load_audio_ffmpeg", side_effect=AssertionError("ffmpeg")
                            ):
                                actual = LOAD_UTILS.load_audio_text_image_video(
                                    wav_path, fs=16000, reduce_channels=reduce
                                )
                            shape = (1600,) if reduce else (channels, 1600)
                            self.assertEqual(tuple(actual.shape), shape)
                            np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)
                            if not reduce:
                                self.assertEqual(
                                    np.abs(actual.numpy()).argmax(axis=1).tolist(),
                                    [320, 1120][:channels],
                                )

    def test_decodes_wav_container_without_treating_header_as_pcm(self):
        samples = _sine_pcm(16000)

        actual = LOAD_UTILS.load_bytes(_wav_bytes(samples, 16000))

        expected = samples.astype(np.float32) / 32768.0
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_resamples_wav_container_to_16khz(self):
        samples = _sine_pcm(8000)

        actual = LOAD_UTILS.load_bytes(_wav_bytes(samples, 8000))

        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(len(actual), 1600)
        self.assertTrue(np.isfinite(actual).all())
        self.assertGreater(float(np.max(np.abs(actual))), 0.1)

    def test_decodes_big_endian_rifx_wav(self):
        samples = np.array([-32768, -1000, 0, 1000, 32767], dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(_rifx_bytes(samples, 16000))

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    def test_recognizes_large_wave_container_variants(self):
        decoded = np.array([0.25, -0.25], dtype=np.float32)
        for marker in (b"RF64", b"BW64"):
            container = marker + b"\xff\xff\xff\xffWAVEplaceholder"
            with self.subTest(marker=marker):
                with mock.patch.object(
                    LOAD_UTILS, "load_audio_text_image_video", return_value=decoded
                ):
                    actual = LOAD_UTILS.load_bytes(container)
                np.testing.assert_array_equal(actual, decoded)

    def test_preserves_raw_int16_pcm_bytes(self):
        samples = np.array([-32768, -12345, 0, 12345, 32767], dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(samples.tobytes())

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    def test_preserves_raw_pcm_with_mp3_sync_like_first_sample(self):
        raw_pcm = b"\xff\xfb\x00\x00\x39\x30\xc7\xcf"
        samples = np.frombuffer(raw_pcm, dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(raw_pcm)

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    def test_preserves_raw_pcm_with_inconsistent_free_format_sync_headers(self):
        raw_pcm = bytearray(np.arange(160, dtype=np.int16).tobytes())
        for offset in (0, 100, 210):
            raw_pcm[offset : offset + 4] = b"\xff\xfb\x00\x00"
        raw_pcm = bytes(raw_pcm)
        samples = np.frombuffer(raw_pcm, dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(raw_pcm)

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    def test_preserves_raw_pcm_with_non_wave_riff_prefix(self):
        raw_pcm = b"RIFF\x00\x00\x00\x00NOPE\x00\x00\x00\x00"
        samples = np.frombuffer(raw_pcm, dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(raw_pcm)

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    def test_no_id3_mp3_never_falls_back_to_raw_pcm(self):
        with mock.patch.object(
            LOAD_UTILS,
            "load_audio_text_image_video",
            side_effect=RuntimeError("decoder unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "complete supported audio file"):
                LOAD_UTILS.load_bytes(NO_ID3_MP3)

    def test_free_format_mp3_never_falls_back_to_raw_pcm(self):
        with mock.patch.object(
            LOAD_UTILS,
            "load_audio_text_image_video",
            side_effect=RuntimeError("decoder unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "complete supported audio file"):
                LOAD_UTILS.load_bytes(_free_format_mp3_bytes())

    def test_adts_aac_never_falls_back_to_raw_pcm(self):
        with mock.patch.object(
            LOAD_UTILS,
            "load_audio_text_image_video",
            side_effect=RuntimeError("decoder unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "complete supported audio file"):
                LOAD_UTILS.load_bytes(_adts_bytes())

    def test_preserves_raw_pcm_with_adts_sync_like_first_sample(self):
        raw_pcm = _adts_bytes(frame_count=1) + b"\x39\x30\xc7\xcf"
        samples = np.frombuffer(raw_pcm, dtype=np.int16)

        actual = LOAD_UTILS.load_bytes(raw_pcm)

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_decodes_adts_aac_consistently_with_file_path(self):
        samples = _sine_pcm(16000, duration=0.25)
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            aac_path = Path(tmpdir) / "tone.aac"
            wav_path.write_bytes(_wav_bytes(samples, 16000))
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-c:a", "aac", "-f", "adts", str(aac_path)],
                check=True,
            )
            expected = LOAD_UTILS.load_audio_text_image_video(str(aac_path), fs=16000)
            actual = LOAD_UTILS.load_bytes(aac_path.read_bytes())

        if hasattr(expected, "detach"):
            expected = expected.detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_aiff_amr_and_caf_never_fall_back_to_raw_pcm(self):
        headers = {
            "aiff": b"FORM\x00\x00\x00\x2eAIFFCOMM",
            "aifc": b"FORM\x00\x00\x00\x2eAIFCFVER",
            "amr": b"#!AMR\n" + b"\x3c" + b"\x00" * 31,
            "amr-wb": b"#!AMR-WB\n" + b"\x04" + b"\x00" * 17,
            "caf": b"caff\x00\x01\x00\x00desc",
        }
        for name, data in headers.items():
            with self.subTest(name), mock.patch.object(
                LOAD_UTILS,
                "load_audio_text_image_video",
                side_effect=RuntimeError("decoder unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "complete supported audio file"):
                    LOAD_UTILS.load_bytes(data)

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_decodes_aiff_amr_and_caf_consistently_with_file_path(self):
        samples = _sine_pcm(16000, duration=0.25)
        # AMR-NB storage file with 12.2 kbit/s frames; ffmpeg ships the decoder
        # but often not the encoder, so build the frames directly.
        rng = np.random.default_rng(0)
        amr = b"#!AMR\n" + b"".join(
            b"\x3c" + rng.integers(0, 256, 31, dtype=np.uint8).tobytes() for _ in range(10)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            wav_path.write_bytes(_wav_bytes(samples, 16000))
            paths = []
            for suffix in (".aiff", ".caf"):
                path = Path(tmpdir) / f"tone{suffix}"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), str(path)],
                    check=True,
                )
                paths.append(path)
            amr_path = Path(tmpdir) / "noise.amr"
            amr_path.write_bytes(amr)
            paths.append(amr_path)

            for path in paths:
                with self.subTest(path.suffix):
                    expected = LOAD_UTILS.load_audio_text_image_video(str(path), fs=16000)
                    actual = LOAD_UTILS.load_bytes(path.read_bytes())
                    if hasattr(expected, "detach"):
                        expected = expected.detach().cpu().numpy()
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_decodes_no_id3_mp3_consistently_with_file_path(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3") as mp3_file:
            mp3_file.write(NO_ID3_MP3)
            mp3_file.flush()
            expected = LOAD_UTILS.load_audio_text_image_video(mp3_file.name, fs=16000)

        actual = LOAD_UTILS.load_bytes(NO_ID3_MP3)

        if hasattr(expected, "detach"):
            expected = expected.detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_rewinds_file_like_audio_between_decoders(self):
        wav_data = _wav_bytes(_sine_pcm(16000), 16000)

        def consume_then_fail(stream):
            stream.read()
            raise RuntimeError("first decoder failed")

        with mock.patch.object(
            LOAD_UTILS.torchaudio, "load", side_effect=consume_then_fail
        ):
            actual = LOAD_UTILS.load_audio_text_image_video(
                io.BytesIO(wav_data), fs=16000
            )

        expected = _sine_pcm(16000).astype(np.float32) / 32768.0
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_ffmpeg_uses_optional_binary_for_stream_when_not_on_path(self):
        provider = mock.Mock()
        provider.get_ffmpeg_exe.return_value = "/optional/bin/ffmpeg"
        samples = np.array([8192, -8192], dtype=np.int16)
        with (
            mock.patch.object(LOAD_UTILS, "torchaudio", None),
            mock.patch("soundfile.read", side_effect=RuntimeError("unsupported container")),
            mock.patch("shutil.which", return_value=None),
            mock.patch.dict(sys.modules, {"imageio_ffmpeg": provider}),
            mock.patch.object(LOAD_UTILS, "run", return_value=mock.Mock(stdout=samples.tobytes())) as run,
        ):
            audio = LOAD_UTILS.load_audio_text_image_video(io.BytesIO(b"audio stream"))

        provider.get_ffmpeg_exe.assert_called_once_with()
        self.assertEqual(run.call_args.args[0][0], "/optional/bin/ffmpeg")
        self.assertIn("pipe:0", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["input"], b"audio stream")
        np.testing.assert_array_equal(audio.numpy(), [0.25, -0.25])

    def test_ffmpeg_does_not_retry_decode_errors_with_another_binary(self):
        provider = mock.Mock()
        failure = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"invalid media")
        with (
            mock.patch("shutil.which", return_value="/system/bin/ffmpeg"),
            mock.patch.dict(sys.modules, {"imageio_ffmpeg": provider}),
            mock.patch.object(LOAD_UTILS, "run", side_effect=failure) as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid media") as error:
                LOAD_UTILS._load_audio_ffmpeg("broken.mp4")

        self.assertIs(error.exception.__cause__, failure)
        run.assert_called_once()
        self.assertIn(run.call_args.args[0][0], ("ffmpeg", "/system/bin/ffmpeg"))
        provider.get_ffmpeg_exe.assert_not_called()

    def test_missing_ffmpeg_suggests_optional_install(self):
        with (
            mock.patch("shutil.which", return_value=None),
            mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}),
            mock.patch.object(LOAD_UTILS, "run", side_effect=FileNotFoundError),
        ):
            with self.assertRaisesRegex(RuntimeError, "pip install imageio-ffmpeg"):
                LOAD_UTILS._load_audio_ffmpeg("recording.mp4")

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_ffmpeg_decodes_file_like_audio(self):
        samples = _sine_pcm(16000)

        actual = LOAD_UTILS._load_audio_ffmpeg(
            io.BytesIO(_wav_bytes(samples, 16000)), sr=16000
        )

        expected = samples.astype(np.float32) / 32768.0
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_ffmpeg_fallback_does_not_double_resample_container(self):
        samples = _sine_pcm(44100, duration=0.25)
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            m4a_path = Path(tmpdir) / "tone.m4a"
            wav_path.write_bytes(_wav_bytes(samples, 44100))
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-c:a", "aac", str(m4a_path)],
                check=True,
            )

            for fs, audio_fs in ((8000, 16000), (16000, 8000), (24000, 16000)):
                with self.subTest(fs=fs, audio_fs=audio_fs):
                    expected = LOAD_UTILS._load_audio_ffmpeg(str(m4a_path), sr=fs)
                    actual = LOAD_UTILS.load_audio_text_image_video(
                        str(m4a_path), fs=fs, audio_fs=audio_fs
                    )
                    np.testing.assert_allclose(
                        actual.detach().cpu().numpy(), expected, atol=1e-6, rtol=0
                    )

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_ffmpeg_fallback_resamples_raw_pcm_once(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for src_sr, dst_sr in ((8000, 16000), (16000, 8000)):
                with self.subTest(src_sr=src_sr, dst_sr=dst_sr):
                    pcm_path = Path(tmpdir) / f"tone_{src_sr}.pcm"
                    pcm_path.write_bytes(_sine_pcm(src_sr, duration=0.1).tobytes())

                    actual = LOAD_UTILS.load_audio_text_image_video(
                        str(pcm_path), fs=dst_sr, audio_fs=src_sr
                    )

                    actual_np = actual.detach().cpu().numpy()
                    self.assertEqual(len(actual_np), round(dst_sr * 0.1))
                    self.assertTrue(np.isfinite(actual_np).all())
                    self.assertGreater(float(np.max(np.abs(actual_np))), 0.1)

    @unittest.skipUnless(LOAD_UTILS.is_ffmpeg_installed(), "ffmpeg is required")
    def test_ffmpeg_fallback_stream_does_not_double_resample_without_torchaudio(self):
        wav_data = _wav_bytes(_sine_pcm(16000, duration=0.1), 16000)
        expected = LOAD_UTILS._load_audio_ffmpeg(io.BytesIO(wav_data), sr=8000)

        with (
            mock.patch.object(LOAD_UTILS, "torchaudio", None),
            mock.patch("soundfile.read", side_effect=RuntimeError("soundfile failed")),
        ):
            actual = LOAD_UTILS.load_audio_text_image_video(
                io.BytesIO(wav_data), fs=8000, audio_fs=16000
            )

        np.testing.assert_allclose(
            actual.detach().cpu().numpy(), expected, atol=1e-6, rtol=0
        )

    def test_empty_waveform_at_another_sample_rate_stays_empty(self):
        backends = [None] if LOAD_UTILS.torchaudio is None else [LOAD_UTILS.torchaudio, None]
        for torchaudio in backends:
            with self.subTest(torchaudio=torchaudio is not None):
                with mock.patch.object(LOAD_UTILS, "torchaudio", torchaudio):
                    actual = LOAD_UTILS.load_audio_text_image_video(
                        LOAD_UTILS.load_bytes(b""), fs=16000, audio_fs=8000
                    )
                self.assertEqual(tuple(actual.shape), (0,))

    def test_corrupt_container_error_is_actionable(self):
        corrupt_wav = b"RIFF\x10\x00\x00\x00WAVEbroken"

        with self.assertRaisesRegex(RuntimeError, "complete supported audio file"):
            LOAD_UTILS.load_bytes(corrupt_wav)


if __name__ == "__main__":
    unittest.main()
