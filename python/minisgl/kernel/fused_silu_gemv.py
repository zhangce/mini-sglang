"""Fused SiLU+mul + GEMV kernel.

Replaces two separate operations with one:
1. SiLU_and_mul(gate_up) → activated
2. F.linear(activated, down_weight) → output

Computes: output = (SiLU(gate) * up) @ weight.T
"""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from .utils import load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module


@functools.cache
def _jit_fused_module(intermediate_size: int) -> "Module":
    args = make_cpp_args(intermediate_size)
    return load_jit(
        "fused_silu_gemv",
        *args,
        cuda_files=["fused_silu_gemv.cu"],
        cuda_wrappers=[("launch", f"FusedSiluGemv<{args}>::run")],
    )


def fused_silu_gemv(
    gate_up: torch.Tensor,     # [batch, 2*intermediate_size] bf16
    weight: torch.Tensor,      # [out_size, intermediate_size] bf16
    output: torch.Tensor,      # [batch, out_size] bf16
) -> None:
    """Compute fused SiLU+mul + GEMV.

    output = (SiLU(gate_up[:, :d]) * gate_up[:, d:]) @ weight.T
    """
    intermediate_size = weight.shape[1]
    module = _jit_fused_module(intermediate_size)
    module.launch(gate_up, weight, output)
