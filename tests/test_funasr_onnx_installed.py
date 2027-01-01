"""Run against an installed wheel/sdist, outside the source package directory."""

import ast
import builtins
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec('funasr_onnx') is None:
    raise unittest.SkipTest('Install the standalone funasr-onnx distribution first.')

import funasr_onnx
import numpy as np
import soundfile as sf
from funasr_onnx.paraformer_online_bin import Paraformer as ParaformerOnline
from funasr_onnx.utils.frontend import WavFrontend, WavFrontendOnline
from funasr_onnx.utils.utils import ONNXRuntimeError


ENTRYPOINTS = (
    funasr_onnx.Paraformer,
    funasr_onnx.ContextualParaformer,
    funasr_onnx.SeacoParaformer,
    ParaformerOnline,
    funasr_onnx.Fsmn_vad,
    funasr_onnx.Fsmn_vad_online,
    funasr_onnx.CT_Transformer,
    funasr_onnx.CT_Transformer_VadRealtime,
    funasr_onnx.SenseVoiceSmall,
)


class InstalledOnnxPackageTest(unittest.TestCase):
    LOADERS = (funasr_onnx.Paraformer, ParaformerOnline,
               funasr_onnx.SenseVoiceSmall, funasr_onnx.Fsmn_vad)

    def test_long_and_empty_hotwords_stay_within_embedding_bounds(self):
        for cls in (funasr_onnx.ContextualParaformer, funasr_onnx.SeacoParaformer):
            with self.subTest(wrapper=cls.__name__):
                model = cls.__new__(cls)
                model.vocab = {'a': 3, 'b': 4}
                model.seg_dict = {}
                matrix, positions = model.proc_hotword(' ab  abababababab ')
                self.assertEqual(matrix.tolist(), [
                    [3, 4, 0, 0, 0, 0, 0, 0, 0, 0],
                    [3, 4, 3, 4, 3, 4, 3, 4, 3, 4],
                    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ])
                self.assertEqual(positions.tolist(), [1, 9, 0])
                for value in ('', '   \t\n'):
                    matrix, positions = model.proc_hotword(value)
                    self.assertEqual(matrix.tolist(), [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
                    self.assertEqual(positions.tolist(), [0])

    def test_batched_timestamps_use_each_input_length(self):
        def features(lengths):
            return np.zeros((len(lengths), max(lengths), 4), dtype=np.float32), np.array(lengths)

        def acoustic_output(feats, lengths):
            peaks = np.zeros((len(lengths), feats.shape[1] * 3), dtype=np.float32)
            for row, length in enumerate(lengths):
                peaks[row, np.linspace(5, length * 3 - 6, 3).round().astype(int)] = 1
            return None, None, np.zeros_like(peaks), peaks

        # Acoustic outputs are synthetic. The installed batching, timestamp and
        # postprocessing code must keep the shorter sample independent of padding.
        for cls in (funasr_onnx.Paraformer, funasr_onnx.ContextualParaformer,
                    funasr_onnx.SeacoParaformer):
            with self.subTest(wrapper=cls.__name__):
                model = cls.__new__(cls)
                model.batch_size = 2
                model.plot_timestamp_to = ''
                model.language = 'zh'
                model.frontend = SimpleNamespace(opts=SimpleNamespace(
                    frame_opts=SimpleNamespace(samp_freq=16000)))
                model.load_data = lambda values, fs: values
                model.extract_feat = features
                model.decode = lambda scores, lens: [['\u4f60', '\u597d'] for _ in range(model._rows)]

                def infer(feats, lengths, *unused):
                    model._rows = len(lengths)
                    return acoustic_output(feats, lengths)

                model.infer = infer
                model.bb_infer = infer
                model.vocab = {'a': 3}
                model.seg_dict = {}
                model.eb_infer = lambda hotwords, lengths: [np.zeros((10, len(hotwords), 4), dtype=np.float32)]
                args = () if cls is funasr_onnx.Paraformer else ('a',)
                single = [model([length], *args)[0] for length in [17, 50]]
                self.assertEqual([x['timestamp'] for x in single], [
                    [[70, 470], [470, 945]], [[70, 670], [1450, 2925]],
                ])
                self.assertEqual(model([17, 50], *args), single)

    def test_failed_batch_keeps_one_result_per_input(self):
        for cls in (funasr_onnx.Paraformer, funasr_onnx.ContextualParaformer,
                    funasr_onnx.SeacoParaformer):
            for timestamp, with_alphas in ((False, False), (True, False), (True, True)):
                with self.subTest(wrapper=cls.__name__, timestamp=timestamp, with_alphas=with_alphas):
                    model = cls.__new__(cls)
                    model.batch_size = 2
                    model.language = 'zh'
                    model.plot_timestamp_to = ''
                    model.frontend = SimpleNamespace(opts=SimpleNamespace(
                        frame_opts=SimpleNamespace(samp_freq=16000)))
                    model.load_data = lambda wavs, fs: wavs
                    model.extract_feat = lambda batch: (np.array(batch), np.full(len(batch), 17))
                    model.vocab = {'a': 3}
                    model.seg_dict = {}
                    model.eb_infer = lambda words, lengths: [np.zeros((10, len(words), 4))]
                    session = SimpleNamespace(get_output_names=lambda: range(4 if timestamp else 2))
                    model.ort_infer = model.ort_infer_bb = session

                    def infer(batch, lengths, *args):
                        if batch[0] < 0:
                            raise ONNXRuntimeError('failed batch')
                        if timestamp:
                            peaks = np.zeros((len(batch), 51))
                            peaks[:, [5, 25, 45]] = 1
                            alphas = np.zeros_like(peaks) if with_alphas else None
                            return batch, lengths, alphas, peaks
                        return batch, lengths

                    model.infer = model.bb_infer = infer
                    model.decode = lambda batch, lengths: [[str(x), '好'] for x in batch]
                    args = () if cls is funasr_onnx.Paraformer else ('a',)
                    expected = [model([x], *args)[0] for x in (1, 2, 3, 4)]
                    empty = ({'preds': '', 'timestamp': [], 'raw_tokens': []}
                             if timestamp else {'preds': ('', [])})
                    result = model([1, 2, -1, -2, 3, 4, -3], *args)
                    self.assertEqual(result, expected[:2] + [empty, empty] + expected[2:] + [empty])

    def test_terminal_abbreviation_preserves_text_and_timestamps(self):
        from funasr_onnx.utils.postprocess_utils import abbr_dispose

        self.assertEqual(abbr_dispose(['a', ' ', 'b']), ['AB'])
        self.assertEqual(abbr_dispose(['a', ' ', 'b'], [[0, 100], [100, 200]]),
                         (['AB'], [[0, 200]]))
        self.assertEqual(abbr_dispose(['a', ' ', 'b', ' ', 'c']), ['ABC'])

    def test_lossless_non_wav_without_sidecar(self):
        samples = (np.arange(4800, dtype=np.int16) - 2400).astype(np.float32) / 32768
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.flac'
            sf.write(path, samples, 16000, subtype='PCM_16')
            before = path.read_bytes()
            for cls in self.LOADERS:
                with self.subTest(loader=cls.__module__):
                    result = cls.__new__(cls).load_data(str(path), fs=16000)
                    self.assertEqual(len(result), 1)
                    np.testing.assert_array_equal(result[0], samples)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ['sample.flac'])

    def test_wav_and_flac_list_preserves_input_order(self):
        first = np.full(800, 0.125, dtype=np.float32)
        second = np.full(1200, -0.25, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / 'first.wav', Path(directory) / 'second.flac']
            for path, samples in zip(paths, [first, second]):
                sf.write(path, samples, 16000, subtype='PCM_16')
            for cls in self.LOADERS:
                with self.subTest(loader=cls.__module__):
                    result = cls.__new__(cls).load_data([str(p) for p in paths], fs=16000)
                    self.assertEqual(len(result), 2)
                    np.testing.assert_array_equal(result[0], first)
                    np.testing.assert_array_equal(result[1], second)
                    self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ['first.wav', 'second.flac'])

    def test_pcm16_matches_normalized_samples(self):
        pcm = np.tile(np.array([-32768, -8192, 0, 8192, 32767], dtype=np.int16), 200)
        samples = pcm.astype(np.float32) / 32768.0
        for method in ('fbank', 'fbank_online'):
            with self.subTest(method=method):
                expected, _ = getattr(WavFrontend(dither=0), method)(samples)
                actual, _ = getattr(WavFrontend(dither=0), method)(pcm)
                self.assertGreater(len(actual), 0)
                np.testing.assert_array_equal(actual, expected)

        vad = funasr_onnx.Fsmn_vad.__new__(funasr_onnx.Fsmn_vad)
        np.testing.assert_array_equal(vad.load_data(pcm)[0], samples)

    def test_pcm16_is_normalized_before_streaming_cache(self):
        def stream(samples):
            frontend = WavFrontendOnline(dither=0)
            # Buffer a partial frame before completing it with the next chunk.
            for chunk in (samples[:160], samples[160:]):
                result = frontend.fbank(chunk[None, :], np.array([len(chunk)]))
            return result

        pcm = np.arange(-400, 400, dtype=np.int16)
        expected = stream(pcm.astype(np.float32) / 32768.0)
        actual = stream(pcm)
        self.assertGreater(actual[1].size, 0)
        for observed, reference in zip(actual, expected):
            np.testing.assert_array_equal(observed, reference)

    def test_waveform_array_is_preserved(self):
        samples = np.linspace(-0.25, 0.25, 320, dtype=np.float32)
        for cls in self.LOADERS:
            with self.subTest(loader=cls.__module__):
                result = cls.__new__(cls).load_data(samples, fs=16000)
                self.assertEqual(len(result), 1)
                self.assertIs(result[0], samples)

    def test_invalid_audio_remains_visible_without_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.flac'
            path.write_bytes(b'not audio')
            for cls in self.LOADERS:
                with self.subTest(loader=cls.__module__):
                    with self.assertRaises(Exception):
                        cls.__new__(cls).load_data(str(path), fs=16000)
                    self.assertEqual(path.read_bytes(), b'not audio')
                    self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ['invalid.flac'])

    def test_installed_distribution_version_and_origin(self):
        distribution = importlib.metadata.distribution('funasr-onnx')
        self.assertEqual(distribution.version, '0.4.14')
        self.assertEqual(
            Path(funasr_onnx.__file__).resolve().parent,
            Path(distribution.locate_file('funasr_onnx')).resolve(),
        )

    def test_installed_modules_have_no_string_exceptions(self):
        offenders = []
        for source in Path(funasr_onnx.__file__).parent.rglob('*.py'):
            for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
                if not isinstance(node, ast.Raise):
                    continue
                literal = node.exc
                if (
                    isinstance(literal, ast.Call)
                    and isinstance(literal.func, ast.Attribute)
                    and literal.func.attr == 'format'
                ):
                    literal = literal.func.value
                if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                    offenders.append(f'{source.name}:{node.lineno}')
        self.assertEqual(offenders, [])

    def check_export_import_error(self, error, expected_type, preserves_cause, hint=None):
        original_import = builtins.__import__

        def broken_export_import(name, *args, **kwargs):
            if name == 'funasr':
                raise error
            return original_import(name, *args, **kwargs)

        # Only the optional exporter import is replaced; constructors are installed code.
        with tempfile.TemporaryDirectory() as model_dir:
            for entrypoint in ENTRYPOINTS:
                with self.subTest(entrypoint=entrypoint.__name__):
                    error.__traceback__ = None
                    with patch('builtins.__import__', side_effect=broken_export_import):
                        with contextlib.redirect_stdout(io.StringIO()):
                            with self.assertRaises(expected_type) as raised:
                                entrypoint(model_dir)
                    if preserves_cause:
                        self.assertIs(raised.exception.__cause__, error)
                        self.assertIn(hint, str(raised.exception))
                        if getattr(error, "name", None) != "funasr":
                            self.assertNotIn("install funasr", str(raised.exception))
                    else:
                        self.assertIs(raised.exception, error)

    def test_missing_transitive_export_dependency_remains_visible(self):
        error = ModuleNotFoundError("No module named 'torchaudio'", name='torchaudio')
        self.check_export_import_error(error, ImportError, True, str(error))

    def test_missing_exporter_names_the_toolkit(self):
        error = ModuleNotFoundError("No module named 'funasr'", name='funasr')
        self.check_export_import_error(error, ImportError, True, "python -m pip install funasr")

    def test_export_import_error_reports_binary_loader_detail(self):
        error = ImportError("incompatible dependency binary")
        self.check_export_import_error(error, ImportError, True, str(error))

    def test_unrelated_export_import_failure_is_not_misreported(self):
        error = RuntimeError('exporter initialization failed')
        self.check_export_import_error(error, RuntimeError, preserves_cause=False)

    def test_failed_model_download_preserves_cause(self):
        original_import = builtins.__import__
        error = OSError('model download failed')

        def failed_download(*args, **kwargs):
            raise error

        def controlled_download_import(name, *args, **kwargs):
            if name == 'modelscope.hub.snapshot_download':
                return SimpleNamespace(snapshot_download=failed_download)
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            missing_model = str(Path(directory) / 'not-downloaded')
            for entrypoint in ENTRYPOINTS:
                with self.subTest(entrypoint=entrypoint.__name__):
                    error.__traceback__ = None
                    with patch('builtins.__import__', side_effect=controlled_download_import):
                        with self.assertRaises(RuntimeError) as raised:
                            entrypoint(missing_model)
                    self.assertIs(raised.exception.__cause__, error)

    def test_missing_onnxruntime_import_preserves_cause(self):
        script = '''
import builtins
import json
original_import = builtins.__import__
def broken_import(name, *args, **kwargs):
    if name == 'onnxruntime':
        raise ModuleNotFoundError("No module named 'onnxruntime'", name='onnxruntime')
    return original_import(name, *args, **kwargs)
builtins.__import__ = broken_import
try:
    import funasr_onnx
except Exception as error:
    print(json.dumps({
        'type': type(error).__name__,
        'cause': type(error.__cause__).__name__,
        'missing': getattr(error.__cause__, 'name', None),
    }))
else:
    print(json.dumps({'type': None}))
'''
        result = subprocess.run(
            [sys.executable, '-c', script], capture_output=True, text=True, timeout=60,
            check=True,
        )
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]), {
            'type': 'ImportError', 'cause': 'ModuleNotFoundError', 'missing': 'onnxruntime',
        })


class InstalledHipSessionTest(unittest.TestCase):
    """Exercise provider selection in both distributions without a GPU."""

    def setUp(self):
        from funasr_onnx import _hip
        from funasr_onnx.utils import utils

        self.utils = utils
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.model = root / 'model.onnx'
        self.library = root / 'libhipgpu.so'
        self.model.touch()
        self.library.touch()
        stack.enter_context(patch.dict(os.environ, FUNASR_HIP_EP=str(self.library)))
        self.pci = stack.enter_context(patch.object(_hip, '_hip_pci_id', return_value='0000:e3:00.0'))
        self.ort = stack.enter_context(patch.object(_hip, 'ort'))
        self.options = stack.enter_context(patch.object(utils, 'SessionOptions')).return_value
        self.name = 'AMDGPUExecutionProvider'
        self.devices = [
            SimpleNamespace(ep_name=self.name, device=SimpleNamespace(metadata={'pci_bus_id': bus}),
                            ep_metadata={'library_path': str(self.library)})
            for bus in ('0000:01:00.0', '0000:E3:00.0')
        ]
        self.ort.get_ep_devices.return_value = self.devices
        self.ort.get_available_providers.return_value = ['CPUExecutionProvider']
        self.session = self.ort.InferenceSession.return_value
        self.assignments = self.session.get_provider_graph_assignment_info
        self.gpu = SimpleNamespace(ep_name=self.name, get_nodes=lambda: [1])
        self.assignments.return_value = [self.gpu]

    def test_registration_selection_and_reuse(self):
        self.utils.OrtInferSession(self.model, 'hip:0', intra_op_num_threads=2)
        self.pci.assert_called_once_with(self.library)
        self.assertEqual(self.options.intra_op_num_threads, 2)
        self.options.add_provider_for_devices.assert_called_once_with(
            [self.devices[1]], {'profile': 'hip'})
        self.options.add_session_config_entry.assert_any_call('session.disable_cpu_ep_fallback', '1')
        self.options.add_session_config_entry.assert_any_call('session.record_ep_graph_assignment_info', '1')
        self.ort.InferenceSession.assert_called_once_with(
            self.model, sess_options=self.options, enable_fallback=False)
        self.ort.get_available_providers.return_value = [self.name]
        self.utils.OrtInferSession(self.model, 'hip:0')
        self.ort.register_execution_provider_library.assert_called_once_with(self.name, str(self.library))

    def test_invalid_configuration_never_runs_on_cpu(self):
        with self.assertRaisesRegex(ValueError, 'hip:0'):
            self.utils.OrtInferSession(self.model, 'hip:1')
        with patch.dict(os.environ, FUNASR_HIP_EP='libhipgpu.so'):
            with self.assertRaisesRegex(ValueError, 'FUNASR_HIP_EP'):
                self.utils.OrtInferSession(self.model, 'hip:0')
        self.pci.assert_not_called()
        self.devices[1].ep_metadata['library_path'] = str(self.model)
        with self.assertRaisesRegex(RuntimeError, 'different library'):
            self.utils.OrtInferSession(self.model, 'hip:0')
        self.devices.pop()
        with self.assertRaisesRegex(RuntimeError, 'did not expose'):
            self.utils.OrtInferSession(self.model, 'hip:0')
        self.ort.InferenceSession.assert_not_called()

    def test_rejects_empty_or_partial_assignment(self):
        cpu = SimpleNamespace(ep_name='CPUExecutionProvider', get_nodes=lambda: [2])
        for parts in ([], [cpu], [self.gpu, cpu]):
            self.assignments.return_value = parts
            with self.assertRaisesRegex(RuntimeError, 'graph assignment'):
                self.utils.OrtInferSession(self.model, 'hip:0')

    def test_run_preserves_options_and_propagates_errors(self):
        model = self.utils.OrtInferSession(self.model, 'hip:0')
        self.session.get_inputs.return_value = [SimpleNamespace(name='x')]
        self.session.get_outputs.return_value = [SimpleNamespace(name='y')]
        options = object()
        self.session.run.side_effect = RuntimeError('HIP failure')
        with self.assertRaisesRegex(RuntimeError, 'HIP failure'):
            model([1], options)
        self.session.run.assert_called_once_with(['y'], {'x': 1}, options)
        self.session.run.side_effect = lambda *args: model([2])
        with self.assertRaisesRegex(RuntimeError, 'one Run'):
            model([1])
        self.session.run.side_effect = None
        self.assertIs(model([3]), self.session.run.return_value)

    def test_cpu_and_numeric_cuda_skip_hip(self):
        cpu, cuda = 'CPUExecutionProvider', 'CUDAExecutionProvider'
        create = Mock()
        create.return_value.get_providers.return_value = [cuda, cpu]
        with patch.object(self.utils, 'InferenceSession', create), \
                patch.object(self.utils, 'get_device', return_value='GPU'), \
                patch.object(self.utils, 'get_available_providers', return_value=[cuda, cpu]):
            for device, expected in ((-1, [cpu]), (0, [cuda, cpu]), ('2', [cuda, cpu])):
                self.utils.OrtInferSession(self.model, device)
                providers = create.call_args.kwargs['providers']
                self.assertEqual([name for name, _ in providers], expected)
                if device != -1:
                    self.assertEqual(providers[0][1]['device_id'], str(device))
        self.pci.assert_not_called()
        self.ort.register_execution_provider_library.assert_not_called()


if __name__ == '__main__':
    unittest.main()

