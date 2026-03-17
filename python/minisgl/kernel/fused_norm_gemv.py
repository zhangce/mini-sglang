"""Fused FusedAddRMSNorm + GEMV kernel.

Replaces two separate kernel calls with one:
1. FusedAddRMSNorm(input, residual, norm_weight, eps) → normed input
2. F.linear(normed_input, gemv_weight) → output

The RMSNorm matches FlashInfer's EXACT accumulation pattern for bit-identical results.
"""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from .utils import load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module


@functools.cache
def _jit_fused_module(hidden_size: int, norm_warps: int) -> "Module":
    args = make_cpp_args(hidden_size, norm_warps)
    return load_jit(
        "fused_add_rmsnorm_gemv",
        *args,
        cuda_files=["fused_add_rmsnorm_gemv.cu"],
        cuda_wrappers=[("launch", f"FusedAddRMSNormGemv<{args}>::run")],
    )


# Global sync flag tensor (allocated once, reused)
_flag_tensor: torch.Tensor | None = None


def _get_flag_tensor(device: torch.device) -> torch.Tensor:
    global _flag_tensor
    if _flag_tensor is None or _flag_tensor.device != device:
        _flag_tensor = torch.zeros(1, dtype=torch.int32, device=device)
    return _flag_tensor


def fused_add_rmsnorm_gemv(
    input: torch.Tensor,       # [batch, hidden_size] bf16 - overwritten with normed output
    residual: torch.Tensor,    # [batch, hidden_size] bf16 - updated in-place
    norm_weight: torch.Tensor, # [hidden_size] bf16
    gemv_weight: torch.Tensor, # [out_size, hidden_size] bf16
    output: torch.Tensor,      # [batch, out_size] bf16 - output buffer
    eps: float,
) -> None:
    """Compute fused FusedAddRMSNorm + GEMV.

    residual = input + residual  (in-place)
    input = RMSNorm(residual, norm_weight, eps)  (in-place)
    output = input @ gemv_weight.T
    """
    hidden_size = input.shape[-1]
    norm_warps = 4  # Matches FlashInfer's config for hidden_size=1024

    flag = _get_flag_tensor(input.device)
    flag.zero_()  # Reset flag before kernel launch (captured in CUDA graph)

    module = _jit_fused_module(hidden_size, norm_warps)
    module.launch(
        input, residual,
        norm_weight,
        gemv_weight,
        output,
        flag,
        eps,
    )
