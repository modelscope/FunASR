"""Jev decision projections for single and streaming marker states."""

import torch
from torch.nn import functional as F


class SingleMarkerProjection(torch.nn.Module):
    """Use the released CUDA projection's accumulator and bias precision for one marker."""

    def __init__(self, linear, *, round_before_bias):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.round_before_bias = round_before_bias

    def forward(self, hidden):
        if not hidden.is_cuda or hidden.dtype != torch.bfloat16 or hidden.numel() != hidden.shape[-1]:
            return F.linear(hidden, self.weight, self.bias)

        vector = hidden.reshape(1, -1)
        if self.round_before_bias:
            projected = torch.mm(vector, self.weight.t())
        else:
            projected = torch.mm(vector, self.weight.t(), out_dtype=torch.float32)
        values = (projected + self.bias).to(hidden.dtype)
        return values.reshape(*hidden.shape[:-1], self.weight.shape[0])
