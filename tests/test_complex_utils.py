import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_complex import functional as FC
from torch_complex.tensor import ComplexTensor

from funasr.frontends.utils import complex_utils

SOURCE = Path(__file__).resolve().parents[1] / "funasr/frontends/utils/complex_utils.py"


def test_complex_utils_imports_and_runs_without_distutils_or_torch_complex():
    code = """
import importlib.abc
import importlib.util
import sys
import torch

class BlockedModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("distutils", "torch_complex") or fullname.startswith(("distutils.", "torch_complex.")):
            raise ImportError(f"{fullname} is unavailable")

sys.meta_path.insert(0, BlockedModules())
spec = importlib.util.spec_from_file_location("complex_utils_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert mod.is_torch_1_8_plus is True
assert mod.is_torch_1_9_plus is True

real = torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float32)
cplx = torch.complex(real, torch.ones_like(real))
assert mod.is_torch_complex_tensor(cplx) is True
assert mod.is_complex(cplx) is True
assert mod.is_complex(real) is False

built = mod.new_complex_like(cplx, (real, torch.zeros_like(real)))
assert torch.equal(built, torch.complex(real, torch.zeros_like(real)))
assert mod.to_double(cplx).dtype == torch.complex128
assert mod.to_float(mod.to_double(cplx)).dtype == torch.complex64
assert mod.complex_norm(cplx).shape == (2,)
assert mod.cat([cplx, cplx], dim=0).shape == (4, 2)
assert mod.stack([cplx, cplx], dim=0).shape == (2, 2, 2)
assert torch.equal(mod.reverse(cplx, dim=0), torch.flip(cplx, dims=(0,)))

batched = torch.stack([cplx, cplx * 2.0], dim=0)
tr = mod.trace(batched)
assert torch.allclose(tr, torch.einsum("...ii->...", batched))

inv = mod.inverse(cplx)
assert torch.allclose(mod.matmul(inv, real), mod.solve(real, cplx), atol=1e-5)
assert torch.allclose(mod.einsum("ij,jk->ik", [real, cplx]), mod.matmul(real, cplx), atol=1e-5)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(SOURCE)],
        check=False,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.7.1", (1, 7)),
        ("1.8.0+cu111", (1, 8)),
        ("1.9.0", (1, 9)),
        ("1.10.0", (1, 10)),
        ("2.10.0+cpu", (2, 10)),
        ("2.14.0a0+git123", (2, 14)),
        ("", (0, 0)),
    ],
)
def test_parse_torch_version_handles_suffixes_and_multidigit_minors(version, expected):
    assert complex_utils._parse_torch_version(version) == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(3, 3), (2, 4, 3, 3)])
def test_trace_supports_native_2d_and_batched_real_and_complex_tensors(monkeypatch, dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    expected = torch.einsum("...ii->...", x)

    monkeypatch.setattr(complex_utils, "FC", None)
    monkeypatch.setattr(complex_utils, "ComplexTensor", None)

    out = complex_utils.trace(x)
    assert out.shape == expected.shape
    assert out.dtype == expected.dtype
    assert torch.allclose(out, expected)

    out.abs().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_trace_supports_complex_tensor():
    real = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
    imag = torch.tensor([[[0.5, -1.0], [1.5, 2.5]]], dtype=torch.float32)
    ct = ComplexTensor(real, imag)

    out = complex_utils.trace(ct)
    expected = FC.trace(ct)
    assert torch.allclose(out.real, expected.real)
    assert torch.allclose(out.imag, expected.imag)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_einsum_list_operands_supports_mixed_real_and_complex(dtype):
    torch.manual_seed(1)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    real = torch.randn(2, 3, dtype=real_dtype)
    cplx = torch.randn(3, 4, dtype=dtype)

    out_list_rc = complex_utils.einsum("ij,jk->ik", [real, cplx])
    out_vararg_rc = complex_utils.einsum("ij,jk->ik", real, cplx)
    assert torch.allclose(out_list_rc, out_vararg_rc)
    assert torch.allclose(out_list_rc, torch.matmul(real.to(dtype), cplx))

    out_tuple_cr = complex_utils.einsum("ij,jk->ik", (cplx.T, real.T))
    assert torch.allclose(out_tuple_cr, torch.matmul(cplx.T, real.T.to(dtype)))


def test_einsum_list_operands_supports_complex_tensor():
    real = torch.randn(2, 3, dtype=torch.float32)
    ct = ComplexTensor(torch.randn(3, 4), torch.randn(3, 4))

    out = complex_utils.einsum("ij,jk->ik", [real, ct])
    expected = FC.einsum("ij,jk->ik", real, ct)
    assert torch.allclose(out.real, expected.real)
    assert torch.allclose(out.imag, expected.imag)


def test_einsum_empty_and_three_operands():
    with pytest.raises(ValueError, match="0 or More than 2 operands"):
        complex_utils.einsum("ij->ji")
    with pytest.raises(ValueError, match="0 or More than 2 operands"):
        complex_utils.einsum("ij->ji", [])

    a = torch.randn(2, 2, dtype=torch.float32)
    b = torch.randn(2, 2, dtype=torch.float32)
    c = torch.randn(2, 2, dtype=torch.float32)
    assert torch.allclose(complex_utils.einsum("ij->ji", [a]), a.T)
    expected3 = torch.einsum("ij,jk,kl->il", a, b, c)
    assert torch.allclose(complex_utils.einsum("ij,jk,kl->il", a, b, c), expected3)
    assert torch.allclose(complex_utils.einsum("ij,jk,kl->il", [a, b, c]), expected3)

    ct = ComplexTensor(torch.randn(2, 2), torch.randn(2, 2))
    native = torch.complex(a, b)
    for operands in ([ct, native, ct], [native, ct, ct]):
        with pytest.raises(ValueError, match="ComplexTensor"):
            complex_utils.einsum("ij,jk,kl->il", operands)


@pytest.mark.parametrize("container", [list, tuple])
def test_einsum_three_complex_tensor_operands_preserve_promotion(container):
    ct = ComplexTensor(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 3.0]))
    wide = ComplexTensor(ct.real.double(), ct.imag.double())
    result = complex_utils.einsum("i,i,i->i", container([wide, ct, ct]))
    z = torch.complex(ct.real, ct.imag)
    torch.testing.assert_close(torch.complex(result.real, result.imag), z.cdouble() * z * z)


@pytest.mark.parametrize("real_index", [0, 1, 2])
def test_einsum_complex_tensor_with_real_weights(real_index):
    ct = ComplexTensor(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 3.0]))
    weights = torch.tensor([2.0, 3.0])
    operands = [ct, ct]
    operands.insert(real_index, weights)
    z = torch.complex(ct.real, ct.imag)
    for result in (
        complex_utils.einsum("i,i,i->i", operands),
        complex_utils.einsum("i,i,i->i", *operands),
    ):
        torch.testing.assert_close(torch.complex(result.real, result.imag), z * z * weights)


@pytest.mark.parametrize("container", [list, tuple])
def test_einsum_sequence_3plus_native_mixed_dtypes_delegates_to_torch(container):
    a = torch.tensor([2.0, 3.0], dtype=torch.float32)
    b = torch.tensor([1.0 + 2.0j, 2.0 + 3.0j], dtype=torch.complex64)
    c = torch.tensor([4.0, 5.0], dtype=torch.float32)
    result_complex = complex_utils.einsum("i,i,i->i", container([a, b, c]))
    torch.testing.assert_close(result_complex, a * b * c)

    a64 = torch.tensor([2.0, 3.0], dtype=torch.float64)
    result_float = complex_utils.einsum("i,i,i->i", container([a64, a, c]))
    torch.testing.assert_close(result_float, a64 * a * c)


def test_cat_and_stack_empty_sequence_match_torch_error():
    for fn, torch_fn in ((complex_utils.cat, torch.cat), (complex_utils.stack, torch.stack)):
        with pytest.raises((RuntimeError, ValueError)) as expected_exc:
            torch_fn([])
        with pytest.raises(type(expected_exc.value)) as actual_exc:
            fn([])
        assert str(actual_exc.value) == str(expected_exc.value)
