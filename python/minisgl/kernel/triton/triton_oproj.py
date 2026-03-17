"""Triton GEMV for o_proj (K=2048, N=1024) using splitK=2.

Uses two tl.dot calls with K=1024 each, which is bit-exact with cuBLAS.
BLOCK_N=16 gives 64 blocks for optimal SM utilization on H100.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _oproj_gemv_kernel(
    x_ptr, w_ptr, out_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n_offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offset < N

    # First half: K=0..1023
    k0 = tl.arange(0, HALF_K)
    x0 = tl.load(x_ptr + k0).to(tl.bfloat16)
    x0_2d = tl.reshape(x0, (1, HALF_K))
    w0 = tl.load(w_ptr + n_offset[:, None] * K + k0[None, :],
                 mask=n_mask[:, None], other=0.0)
    acc = tl.dot(x0_2d, tl.trans(w0), out_dtype=tl.float32)

    # Second half: K=1024..2047
    k1 = HALF_K + tl.arange(0, HALF_K)
    x1 = tl.load(x_ptr + k1).to(tl.bfloat16)
    x1_2d = tl.reshape(x1, (1, HALF_K))
    w1 = tl.load(w_ptr + n_offset[:, None] * K + k1[None, :],
                 mask=n_mask[:, None], other=0.0)
    acc += tl.dot(x1_2d, tl.trans(w1), out_dtype=tl.float32)

    tl.store(out_ptr + n_offset, tl.reshape(acc.to(tl.bfloat16), (BLOCK_N,)), mask=n_mask)


def triton_oproj(
    x: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """o_proj GEMV: output = x @ weight.T (K=2048, N=1024).

    Bit-exact with cuBLAS F.linear for K=2048 using splitK=2.
    """
    x_flat = x.view(-1)
    N, K = weight.shape
    if output is None:
        output = torch.empty(N, device=x.device, dtype=x.dtype)

    BLOCK_N = 16
    grid = ((N + BLOCK_N - 1) // BLOCK_N,)
    _oproj_gemv_kernel[grid](
        x_flat, weight, output,
        N=N, K=K, BLOCK_N=BLOCK_N, HALF_K=K // 2,
    )
    return output
