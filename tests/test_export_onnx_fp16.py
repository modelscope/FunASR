"""CPU file-conversion contract. CUDA hooks are not a GPU test."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from funasr.utils.export_utils import _onnx_opt_for_encdec


class _Model(torch.nn.Module):
    export_name = "model"

    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Identity()

    def forward(self, x):
        return self.decoder(x)

    def export_dummy_inputs(self):
        return torch.zeros(2, dtype=torch.int32)


def _cast_graph(label, bias):
    import onnx
    from onnx import TensorProto as T, helper as h

    return h.make_graph(
        [h.make_node("Cast", ["x"], [label + "_cast"], to=T.FLOAT),
         h.make_node("Add", [label + "_cast", label + "_bias"], [label + "_out"])],
        label, [], [h.make_tensor_value_info(label + "_out", T.FLOAT, [2])],
        [onnx.numpy_helper.from_array(np.array(bias, dtype="float32"), label + "_bias")],
    )


def _model(graph):
    from onnx import helper

    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ("onnx", "onnxruntime", "onnxconverter_common")),
                     "requires ONNX, ONNX Runtime and onnxconverter-common")
class OnnxFp16ExportTest(unittest.TestCase):
    def test_converts_fp32_graph_to_fp16(self):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto as T, helper as h

        graph = _cast_graph("case", [1, 1])
        graph.input.extend([h.make_tensor_value_info("x", T.INT32, [2])])
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "model_hook.onnx"
            onnx.save(_model(graph), original)
            before = original.read_bytes()
            # A cached FP32 graph is the public input to this conversion step.
            with mock.patch.object(torch.Tensor, "cuda", lambda x: x), mock.patch.object(
                torch.nn.Module, "cuda", lambda m: m
            ), mock.patch.object(torch.onnx, "export", side_effect=AssertionError("unexpected re-export")):
                _onnx_opt_for_encdec(_Model(), tmp, enable_fp16=False)
            self.assertEqual(original.read_bytes(), before)
            path = Path(tmp) / "model_hook_fp16.onnx"
            onnx.checker.check_model(str(path), full_check=True)
            result = onnx.load(path)
            self.assertIn(T.FLOAT16, [t.data_type for t in result.graph.initializer])
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.assertEqual(session.get_inputs()[0].type, "tensor(int32)")
            self.assertEqual(session.get_outputs()[0].type, "tensor(float)")
            value, = session.run(None, {"x": np.array([2, -3], dtype=np.int32)})
            np.testing.assert_array_equal(value, [3.0, -2.0])

    def test_fresh_single_tensor_export_keeps_dynamic_batch(self):
        import onnx
        import onnxruntime as ort

        class Projector(_Model):
            def __init__(self):
                super().__init__()
                self.decoder = torch.nn.Linear(4, 3)
                with torch.no_grad():
                    self.decoder.weight.fill_(0.25)
                    self.decoder.bias.fill_(0.5)

            def export_dummy_inputs(self):
                return torch.arange(8, dtype=torch.float32).reshape(2, 4)

            def export_input_names(self):
                return ["x"]

            def export_output_names(self):
                return ["y"]

            def export_dynamic_axes(self):
                return {"x": {0: "batch"}, "y": {0: "batch"}}

        model = Projector().eval()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(torch.Tensor, "cuda", lambda x: x), mock.patch.object(
                torch.nn.Module, "cuda", lambda m: m
            ):
                _onnx_opt_for_encdec(model, tmp, enable_fp16=False)

            # Export with two rows, then execute both saved graphs with three.
            x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            expected = model(x).detach().numpy()
            for name in ("model_hook.onnx", "model_hook_fp16.onnx"):
                with self.subTest(name=name):
                    path = str(Path(tmp) / name)
                    onnx.checker.check_model(path, full_check=True)
                    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                    self.assertEqual(session.get_inputs()[0].type, "tensor(float)")
                    self.assertEqual(session.get_outputs()[0].type, "tensor(float)")
                    output, = session.run(None, {"x": x.numpy()})
                    np.testing.assert_allclose(output, expected, rtol=1e-3, atol=1e-3)

    def test_both_branches_preserve_cast_semantics(self):
        import onnxruntime as ort
        from onnx import TensorProto as T, helper as h
        from funasr.utils.onnx_fp16 import convert

        then = _cast_graph("then", [1, 1])
        other = _cast_graph("else", [-1, -1])
        # Node names are optional; identical names in separate graphs must
        # not accidentally select or exclude a node in the other branch.
        for branch in (then, other):
            branch.node[0].name = "shared"
        branch = h.make_node("If", ["condition"], ["y"], then_branch=then, else_branch=other)
        source = _model(h.make_graph([branch], "outer", [
            h.make_tensor_value_info("condition", T.BOOL, []),
            h.make_tensor_value_info("x", T.INT32, [2]),
        ], [h.make_tensor_value_info("y", T.FLOAT, [2])]))
        before = source.SerializeToString()
        session = ort.InferenceSession(convert(source).SerializeToString(), providers=["CPUExecutionProvider"])
        self.assertEqual(source.SerializeToString(), before)
        for condition, expected in ((True, [3., -2.]), (False, [1., -4.])):
            with self.subTest(condition=condition):
                result, = session.run(None, {"condition": np.asarray(condition),
                                             "x": np.asarray([2, -3], dtype=np.int32)})
                np.testing.assert_array_equal(result, expected)
