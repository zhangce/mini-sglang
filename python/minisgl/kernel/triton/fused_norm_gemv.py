"""Fused RMSNorm + GEMV Triton kernel (no activation).

Fuses fused_add_rmsnorm + GEMV into a single kernel for batch_size=1 decode.
Used for input_layernorm + QKV projection and O_proj cases.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_norm_gemv_kernel(
    x_ptr,              # [K] input
    residual_ptr,       # [K] residual (updated in-place by block 0)
    norm_weight_ptr,    # [K] RMSNorm weight
    gemv_weight_ptr,    # [N, K] GEMV weight matrix
    output_ptr,         # [N] output
    N,                  # output dimension
    K: tl.constexpr,    # hidden dimension
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WRITE_RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    n_offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offset < N

    # ============ Prologue: fused_add_rmsnorm ============
    k_range = tl.arange(0, K)

    x_vals = tl.load(x_ptr + k_range).to(tl.float32)
    res_vals = tl.load(residual_ptr + k_range).to(tl.float32)
    new_res = res_vals + x_vals

    sq_sum = tl.sum(new_res * new_res, axis=0)
    rms_rcp = tl.math.rsqrt(sq_sum / K + eps)
    norm_w = tl.load(norm_weight_ptr + k_range).to(tl.float32)
    normed = (new_res * rms_rcp * norm_w).to(tl.bfloat16)

    # Block 0 writes updated residual (skip for large N to avoid race condition)
    if WRITE_RESIDUAL:
        if pid == 0:
            tl.store(residual_ptr + k_range, new_res.to(tl.bfloat16))

    # ============ GEMV ============
    normed_2d = tl.reshape(normed, (1, K))

    # Load weight tile [BLOCK_N, K]
    w_tile = tl.load(
        gemv_weight_ptr + n_offset[:, None] * K + k_range[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )

    # GEMV: [1, K] @ [K, BLOCK_N] -> [1, BLOCK_N]
    acc = tl.dot(normed_2d, tl.trans(w_tile), out_dtype=tl.float32)
    tl.store(output_ptr + n_offset, tl.reshape(acc.to(tl.bfloat16), (BLOCK_N,)), mask=n_mask)


def fused_norm_gemv(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    gemv_weight: torch.Tensor,
    eps: float = 1e-6,
    output: torch.Tensor | None = None,
    write_residual: bool = True,
) -> torch.Tensor:
    """Fused fused_add_rmsnorm + GEMV.

    Modifies residual in-place (if write_residual=True).
    gemv_weight: [N, K] weight matrix.
    Returns: [N] output.
    """
    x_flat = x.view(-1)
    res_flat = residual.view(-1)
    K = x_flat.shape[0]
    N = gemv_weight.shape[0]

    if output is None:
        output = torch.empty(N, device=x.device, dtype=x.dtype)

    BLOCK_N = 32
    grid = ((N + BLOCK_N - 1) // BLOCK_N,)

    _fused_norm_gemv_kernel[grid](
        x_flat, res_flat, norm_weight, gemv_weight, output,
        N=N, K=K, eps=eps,
        BLOCK_N=BLOCK_N,
        WRITE_RESIDUAL=write_residual,
    )
    return output
