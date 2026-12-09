"""Beamformer module."""

import re
from typing import Sequence
from typing import Tuple
from typing import Union

import torch

try:
    from torch_complex import functional as FC
    from torch_complex.tensor import ComplexTensor
except ImportError:
    FC = None
    ComplexTensor = None


def _parse_torch_version(version: str) -> Tuple[int, int]:
    match = re.match(r"^\s*(\d+)\.(\d+)", version)
    if match is None:
        return (0, 0)
    return int(match.group(1)), int(match.group(2))


def _is_complex_tensor(x) -> bool:
    return ComplexTensor is not None and isinstance(x, ComplexTensor)


EPS = torch.finfo(torch.double).eps
_torch_version = _parse_torch_version(torch.__version__)
is_torch_1_8_plus = _torch_version >= (1, 8)
is_torch_1_9_plus = _torch_version >= (1, 9)


def new_complex_like(
    ref: Union[torch.Tensor, "ComplexTensor"],
    real_imag: Tuple[torch.Tensor, torch.Tensor],
):
    """New complex like.
    
        Args:
            ref: TODO.
            real_imag: TODO.
        """
    if _is_complex_tensor(ref):
        return ComplexTensor(*real_imag)
    elif is_torch_complex_tensor(ref):
        return torch.complex(*real_imag)
    else:
        raise ValueError("Please update your PyTorch version to 1.9+ for complex support.")


def is_torch_complex_tensor(c):
    """Is torch complex tensor.
    
        Args:
            c: TODO.
        """
    return not _is_complex_tensor(c) and is_torch_1_9_plus and torch.is_complex(c)


def is_complex(c):
    """Is complex.
    
        Args:
            c: TODO.
        """
    return _is_complex_tensor(c) or is_torch_complex_tensor(c)


def to_double(c):
    """To double.
    
        Args:
            c: TODO.
        """
    if not _is_complex_tensor(c) and is_torch_1_9_plus and torch.is_complex(c):
        return c.to(dtype=torch.complex128)
    else:
        return c.double()


def to_float(c):
    """To float.
    
        Args:
            c: TODO.
        """
    if not _is_complex_tensor(c) and is_torch_1_9_plus and torch.is_complex(c):
        return c.to(dtype=torch.complex64)
    else:
        return c.float()


def cat(seq: Sequence[Union["ComplexTensor", torch.Tensor]], *args, **kwargs):
    """Cat.
    
        Args:
            seq: TODO.
            *args: Variable positional arguments.
            **kwargs: Additional keyword arguments.
        """
    if not isinstance(seq, (list, tuple)):
        raise TypeError(
            "cat(): argument 'tensors' (position 1) must be tuple of Tensors, " "not Tensor"
        )
    if len(seq) == 0:
        return torch.cat(seq, *args, **kwargs)
    if _is_complex_tensor(seq[0]):
        return FC.cat(seq, *args, **kwargs)
    else:
        return torch.cat(seq, *args, **kwargs)


def complex_norm(c: Union[torch.Tensor, "ComplexTensor"], dim=-1, keepdim=False) -> torch.Tensor:
    """Complex norm.
    
        Args:
            c: TODO.
            dim: TODO.
            keepdim: TODO.
        """
    if not is_complex(c):
        raise TypeError("Input is not a complex tensor.")
    if is_torch_complex_tensor(c):
        return torch.norm(c, dim=dim, keepdim=keepdim)
    else:
        return torch.sqrt((c.real**2 + c.imag**2).sum(dim=dim, keepdim=keepdim) + EPS)


def einsum(equation, *operands):
    # NOTE: Do not mix ComplexTensor and torch.complex in the input!
    # NOTE (wangyou): Until PyTorch 1.9.0, torch.einsum does not support
    # mixed input with complex and real tensors.
    """Einsum.
    
        Args:
            equation: TODO.
            *operands: Variable positional arguments.
        """
    if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
        operands = tuple(operands[0])
    if len(operands) == 0:
        raise ValueError("0 or More than 2 operands are not supported.")
    if len(operands) == 1:
        complex_module = FC if _is_complex_tensor(operands[0]) else torch
        return complex_module.einsum(equation, *operands)
    elif len(operands) != 2:
        has_ct = [_is_complex_tensor(op) for op in operands]
        if all(has_ct):
            if all(op.dtype == operands[0].dtype for op in operands[1:]):
                return FC.einsum(equation, *operands)
            raise ValueError("0 or More than 2 operands are not supported.")
        if any(has_ct):
            raise ValueError("0 or More than 2 operands are not supported.")
        return torch.einsum(equation, *operands)
    a, b = operands
    if _is_complex_tensor(a) or _is_complex_tensor(b):
        return FC.einsum(equation, a, b)
    elif is_torch_1_9_plus and (torch.is_complex(a) or torch.is_complex(b)):
        if not torch.is_complex(a):
            o_real = torch.einsum(equation, a, b.real)
            o_imag = torch.einsum(equation, a, b.imag)
            return torch.complex(o_real, o_imag)
        elif not torch.is_complex(b):
            o_real = torch.einsum(equation, a.real, b)
            o_imag = torch.einsum(equation, a.imag, b)
            return torch.complex(o_real, o_imag)
        else:
            return torch.einsum(equation, a, b)
    else:
        return torch.einsum(equation, a, b)


def inverse(c: Union[torch.Tensor, "ComplexTensor"]) -> Union[torch.Tensor, "ComplexTensor"]:
    """Inverse.
    
        Args:
            c: TODO.
        """
    if _is_complex_tensor(c):
        return c.inverse2()
    else:
        return c.inverse()


def matmul(
    a: Union[torch.Tensor, "ComplexTensor"], b: Union[torch.Tensor, "ComplexTensor"]
) -> Union[torch.Tensor, "ComplexTensor"]:
    # NOTE: Do not mix ComplexTensor and torch.complex in the input!
    # NOTE (wangyou): Until PyTorch 1.9.0, torch.matmul does not support
    # multiplication between complex and real tensors.
    """Matmul.
    
        Args:
            a: TODO.
            b: TODO.
        """
    if _is_complex_tensor(a) or _is_complex_tensor(b):
        return FC.matmul(a, b)
    elif is_torch_1_9_plus and (torch.is_complex(a) or torch.is_complex(b)):
        if not torch.is_complex(a):
            o_real = torch.matmul(a, b.real)
            o_imag = torch.matmul(a, b.imag)
            return torch.complex(o_real, o_imag)
        elif not torch.is_complex(b):
            o_real = torch.matmul(a.real, b)
            o_imag = torch.matmul(a.imag, b)
            return torch.complex(o_real, o_imag)
        else:
            return torch.matmul(a, b)
    else:
        return torch.matmul(a, b)


def trace(a: Union[torch.Tensor, "ComplexTensor"]):
    # NOTE (wangyou): until PyTorch 1.9.0, torch.trace does not
    # support bacth processing. Use FC.trace() as fallback.
    """Trace.
    
        Args:
            a: TODO.
        """
    if _is_complex_tensor(a):
        return FC.trace(a)
    return a.diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def reverse(a: Union[torch.Tensor, "ComplexTensor"], dim=0):
    """Reverse.
    
        Args:
            a: TODO.
            dim: TODO.
        """
    if _is_complex_tensor(a):
        return FC.reverse(a, dim=dim)
    else:
        return torch.flip(a, dims=(dim,))


def solve(b: Union[torch.Tensor, "ComplexTensor"], a: Union[torch.Tensor, "ComplexTensor"]):
    """Solve the linear equation ax = b."""
    # NOTE: Do not mix ComplexTensor and torch.complex in the input!
    # NOTE (wangyou): Until PyTorch 1.9.0, torch.solve does not support
    # mixed input with complex and real tensors.
    if _is_complex_tensor(a) or _is_complex_tensor(b):
        if _is_complex_tensor(a) and _is_complex_tensor(b):
            return FC.solve(b, a, return_LU=False)
        else:
            return matmul(inverse(a), b)
    elif is_torch_1_9_plus and (torch.is_complex(a) or torch.is_complex(b)):
        if torch.is_complex(a) and torch.is_complex(b):
            return torch.linalg.solve(a, b)
        else:
            return matmul(inverse(a), b)
    else:
        if is_torch_1_8_plus:
            return torch.linalg.solve(a, b)
        else:
            return torch.solve(b, a)[0]


def stack(seq: Sequence[Union["ComplexTensor", torch.Tensor]], *args, **kwargs):
    """Stack.
    
        Args:
            seq: TODO.
            *args: Variable positional arguments.
            **kwargs: Additional keyword arguments.
        """
    if not isinstance(seq, (list, tuple)):
        raise TypeError(
            "stack(): argument 'tensors' (position 1) must be tuple of Tensors, " "not Tensor"
        )
    if len(seq) == 0:
        return torch.stack(seq, *args, **kwargs)
    if _is_complex_tensor(seq[0]):
        return FC.stack(seq, *args, **kwargs)
    else:
        return torch.stack(seq, *args, **kwargs)
