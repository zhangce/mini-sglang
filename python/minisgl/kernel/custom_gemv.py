"""Custom CUDA GEMV kernel for M=1, optimized for H100.

Computes y = x @ W^T where x is [K], W is [N, K], y is [N].
"""
import functools
import torch
from .utils import load_jit, make_cpp_args


@functools.cache
def _jit_custom_gemv_module(k_size: int, n_block: int):
    args = make_cpp_args(k_size, n_block)
    return load_jit(
        "custom_gemv",
        *args,
        cuda_files=["custom_gemv.cu"],
        cuda_wrappers=[("launch", f"CustomGEMV<{args}>::run")],
    )


def custom_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor | None = None,
    n_block: int = 4,
) -> torch.Tensor:
    """Custom GEMV: y = x @ W^T.

    x: [K] or [1, K]
    weight: [N, K]
    output: [N] (optional)
    """
    x_flat = x.view(-1)
    K = x_flat.shape[0]
    N = weight.shape[0]

    if output is None:
        output = torch.empty(N, device=x.device, dtype=x.dtype)

    module = _jit_custom_gemv_module(K, n_block)
    module.launch(x_flat, weight, output)
    return output
