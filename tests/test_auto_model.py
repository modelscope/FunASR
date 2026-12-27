import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

import funasr
from funasr.auto.auto_model import AutoModel


class TestAutoModel(unittest.TestCase):

    def setUp(self):
        self.base_kwargs = {
            "model": "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            "vad_model": "fsmn-vad",
            "punc_model": "ct-punc",
            "device": "cpu",
            "batch_size": 1,
            "disable_update": True,
        }

    def test_vda_model_typo_reports_vad_model_parameter(self):
        with self.assertRaisesRegex(
            TypeError,
            r"`vda_model`.*`vad_model`",
        ):
            AutoModel(vda_model="fsmn-vad", disable_update=True)

    def test_merge_thr_in_cb_model(self):
        kwargs = self.base_kwargs.copy()
        kwargs["spk_model"] = "cam++"
        merge_thr = 0.5
        kwargs["spk_kwargs"] = {"cb_kwargs": {"merge_thr": merge_thr}}
        model = AutoModel(**kwargs)
        self.assertEqual(model.cb_model.model_config['merge_thr'], merge_thr)
        # res = model.generate(input="/test.wav",
        #              batch_size_s=300)

    def test_generate_switches_output_directory(self):
        import yaml

        template = Path(funasr.__file__).parent / "models/fsmn_vad_streaming/template.yaml"
        config = yaml.safe_load(template.read_text(encoding="utf-8"))
        config.update(frontend="WavFrontendOnline", device="cpu", disable_update=True, disable_pbar=True)
        model = AutoModel(**config)
        audio = np.zeros(16000, dtype=np.float32)
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            text = a / "1best_recog/text"
            text.parent.mkdir(parents=True)
            text.write_text("stale data\n", encoding="utf-8")
            model.generate(input=audio, key="skip")
            self.assertFalse(hasattr(model.model, "writer"))
            model.generate(input=audio, key="first", output_dir=str(a))
            try:
                model.generate(input=audio, key="second", output_dir=str(a))
                model.generate(input=audio, key="omit")
                model.generate(input=audio, key="other", output_dir=str(b))
                model.generate(input=audio, key="last", output_dir=str(a))
            finally:
                model.model.writer.close()

            def keys(path):
                return [line.split()[0] for line in path.read_text(encoding="utf-8").splitlines()]

            self.assertEqual(keys(text), ["first", "second", "last"])
            self.assertEqual(keys(b / "1best_recog/text"), ["other"])

    def test_vad_does_not_write_segments_to_asr_output(self):
        from unittest.mock import Mock

        for vad_options in ({}, {"output_dir": "segments"}):
            with self.subTest(vad_options=vad_options):
                model = AutoModel.__new__(AutoModel)
                model.kwargs = {"frontend": None, "device": "cpu", "disable_pbar": True}
                model.vad_kwargs = vad_options.copy()
                model.spk_model = model.punc_model = None
                model.vad_model = torch.nn.Linear(1, 1)
                model.model = torch.nn.Linear(1, 1)
                model.vad_model.inference = Mock(
                    return_value=([{"key": "utt", "value": [[0, 500]]}], {})
                )
                model.model.inference = Mock(return_value=([{"text": "hello"}], {}))

                model.generate(input=np.zeros(16000, dtype=np.float32), output_dir="asr")

                self.assertEqual(model.model.inference.call_args.kwargs["output_dir"], "asr")
                self.assertEqual(
                    model.vad_model.inference.call_args.kwargs.get("output_dir"),
                    vad_options.get("output_dir"),
                )

    def test_output_alias_reuses_writer(self):
        from funasr.utils.datadir_writer import DatadirWriter

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "A"
            directory.mkdir()
            with DatadirWriter(directory) as writer:
                self.assertIs(writer.for_directory(directory / ".." / "A"), writer)

    def test_output_alias_preserves_records(self):
        from funasr.utils.datadir_writer import DatadirWriter

        for first, alias, switch in (("Out", "out", False), ("Out", "out", True), ("が", "か\u3099", False)):
            with self.subTest(alias=alias, switch=switch), tempfile.TemporaryDirectory() as root:
                original, target = Path(root) / first, Path(root) / alias
                writer = DatadirWriter(original)
                try:
                    writer["text"]["k0"] = "first"
                    if switch:
                        writer = writer.for_directory(Path(root) / "B")
                        writer["text"]["other"] = "second"
                    if not target.exists():
                        # Preserve the inode on filesystems that distinguish the two spellings.
                        original.rename(target)
                    writer = writer.for_directory(target)
                    writer["text"]["k1"] = "last"
                finally:
                    writer.close()

                self.assertEqual((target / "text").read_text(encoding="utf-8"), "k0 first\nk1 last\n")

    def test_progress_callback_called(self):
        class DummyModel:
            def __init__(self):
                self.param = torch.nn.Parameter(torch.zeros(1))

            def parameters(self):
                return iter([self.param])

            def eval(self):
                pass

            def inference(self, data_in=None, **kwargs):
                results = [{"text": str(d)} for d in data_in]
                return results, {"batch_data_time": 1}

        am = AutoModel.__new__(AutoModel)
        am.model = DummyModel()
        am.kwargs = {"batch_size": 2, "disable_pbar": True}

        progress = []

        res = AutoModel.inference(
            am,
            ["a", "b", "c"],
            progress_callback=lambda idx, total: progress.append((idx, total)),
        )

        self.assertEqual(len(progress), 2)
        self.assertEqual(progress, [(2, 3), (3, 3)])

    def test_import_submodules_records_failures(self):
        old_errors = dict(funasr._IMPORT_ERRORS)
        old_tracebacks = dict(funasr._IMPORT_ERROR_TRACEBACKS)
        package_name = "funasr_import_probe_pkg"

        with tempfile.TemporaryDirectory() as tmp_dir:
            package_dir = Path(tmp_dir) / package_name
            package_dir.mkdir()
            (package_dir / "__init__.py").write_text("", encoding="utf-8")
            (package_dir / "broken.py").write_text(
                'raise RuntimeError("boom optional dependency")\n', encoding="utf-8"
            )
            sys.path.insert(0, tmp_dir)
            try:
                funasr._IMPORT_ERRORS.clear()
                funasr._IMPORT_ERROR_TRACEBACKS.clear()
                package = importlib.import_module(package_name)

                imported = funasr.import_submodules(package)

                failed_module = f"{package_name}.broken"
                self.assertEqual(imported, {})
                self.assertIn(failed_module, funasr._IMPORT_ERRORS)
                self.assertIn("boom optional dependency", funasr._IMPORT_ERRORS[failed_module])
                self.assertIn(failed_module, funasr._IMPORT_ERROR_TRACEBACKS)
            finally:
                sys.path.remove(tmp_dir)
                for module_name in list(sys.modules):
                    if module_name == package_name or module_name.startswith(package_name + "."):
                        sys.modules.pop(module_name, None)
                funasr._IMPORT_ERRORS.clear()
                funasr._IMPORT_ERRORS.update(old_errors)
                funasr._IMPORT_ERROR_TRACEBACKS.clear()
                funasr._IMPORT_ERROR_TRACEBACKS.update(old_tracebacks)

    def test_import_submodules_strict_import_raises(self):
        old_strict_import = funasr._STRICT_IMPORT
        package_name = "funasr_import_strict_probe_pkg"

        with tempfile.TemporaryDirectory() as tmp_dir:
            package_dir = Path(tmp_dir) / package_name
            package_dir.mkdir()
            (package_dir / "__init__.py").write_text("", encoding="utf-8")
            (package_dir / "broken.py").write_text(
                'raise RuntimeError("strict optional dependency")\n', encoding="utf-8"
            )
            sys.path.insert(0, tmp_dir)
            try:
                funasr._STRICT_IMPORT = True
                package = importlib.import_module(package_name)

                with self.assertRaisesRegex(RuntimeError, "strict optional dependency"):
                    funasr.import_submodules(package)
            finally:
                funasr._STRICT_IMPORT = old_strict_import
                sys.path.remove(tmp_dir)
                for module_name in list(sys.modules):
                    if module_name == package_name or module_name.startswith(package_name + "."):
                        sys.modules.pop(module_name, None)

    def test_unregistered_model_reports_import_failures(self):
        old_errors = dict(funasr._IMPORT_ERRORS)
        try:
            funasr._IMPORT_ERRORS.clear()
            funasr._IMPORT_ERRORS["funasr.models.fake_model"] = (
                "ModuleNotFoundError: No module named 'fake_dep'"
            )

            with self.assertRaises(RuntimeError) as context:
                AutoModel.build_model(
                    model="missing_model",
                    model_conf={},
                    device="cpu",
                    ncpu=1,
                )

            message = str(context.exception)
            self.assertIn("missing_model", message)
            self.assertIn("funasr.models.fake_model", message)
            self.assertIn("fake_dep", message)
            self.assertIn("FUNASR_IMPORT_DEBUG", message)
            self.assertIn("FUNASR_STRICT_IMPORT", message)
        finally:
            funasr._IMPORT_ERRORS.clear()
            funasr._IMPORT_ERRORS.update(old_errors)


if __name__ == '__main__':
    unittest.main()
