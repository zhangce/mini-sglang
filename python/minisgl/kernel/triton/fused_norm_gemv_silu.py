"""Fused RMSNorm + GEMV + SiLU_and_mul Triton kernel.

Fuses fused_add_rmsnorm + gate_up projection + silu_and_mul into a single kernel
for batch_size=1 decode. Each block computes both gate[i] and up[i] elements and
applies SiLU in-place, outputting the final MLP intermediate result directly.

Uses manual SiLU computation: gate / (1 + exp(-gate)) * up in fp32,
which matches FlashInfer's silu_and_mul bit-exactly (verified 200/200 seeds).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_norm_gemv_silu_kernel(
    x_ptr,              # [K] input
    residual_ptr,       # [K] residual (updated in-place by block 0)
    norm_weight_ptr,    # [K] RMSNorm weight
    gemv_weight_ptr,    # [2*N, K] GEMV weight matrix (gate || up, N=intermediate_size)
    output_ptr,         # [N] output after SiLU_and_mul
    N,                  # intermediate_size (half of gate_up output dim)
    K: tl.constexpr,    # hidden dimension (must be 1024)
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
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

    # Block 0 writes updated residual
    if pid == 0:
        tl.store(residual_ptr + k_range, new_res.to(tl.bfloat16))

    # ============ GEMV: compute gate and up tiles ============
    normed_2d = tl.reshape(normed, (1, K))

    # Load gate weight tile [BLOCK_N, K] (rows 0..N-1)
    gate_w = tl.load(
        gemv_weight_ptr + n_offset[:, None] * K + k_range[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )
    # Load up weight tile [BLOCK_N, K] (rows N..2N-1)
    up_w = tl.load(
        gemv_weight_ptr + (n_offset + N)[:, None] * K + k_range[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )

    # Compute gate = normed @ gate_w.T  [1, BLOCK_N]
    gate_acc = tl.dot(normed_2d, tl.trans(gate_w), out_dtype=tl.float32)
    # Compute up = normed @ up_w.T  [1, BLOCK_N]
    up_acc = tl.dot(normed_2d, tl.trans(up_w), out_dtype=tl.float32)

    # ============ SiLU_and_mul: gate / (1 + exp(-gate)) * up ============
    # Must round through bf16 to match the precision chain of separate kernels:
    # GEMV→bf16→SiLU(bf16→f32)→bf16
    gate_f = tl.reshape(gate_acc.to(tl.bfloat16), (BLOCK_N,)).to(tl.float32)
    up_f = tl.reshape(up_acc.to(tl.bfloat16), (BLOCK_N,)).to(tl.float32)
    silu_out = gate_f / (1.0 + tl.exp(-gate_f)) * up_f

    tl.store(output_ptr + n_offset, silu_out.to(tl.bfloat16), mask=n_mask)


def fused_norm_gemv_silu(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    gemv_weight: torch.Tensor,
    eps: float = 1e-6,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused fused_add_rmsnorm + gate_up GEMV + silu_and_mul.

    Modifies residual in-place.
    gemv_weight: [2*N, K] where first N rows are gate, last N rows are up.
    Returns: [N] silu_and_mul output.
    """
    x_flat = x.view(-1)
    res_flat = residual.view(-1)
    K = x_flat.shape[0]
    total_N = gemv_weight.shape[0]  # 2*N
    N = total_N // 2  # intermediate_size

    if output is None:
        output = torch.empty(N, device=x.device, dtype=x.dtype)

    BLOCK_N = 16
    grid = ((N + BLOCK_N - 1) // BLOCK_N,)

    _fused_norm_gemv_silu_kernel[grid](
        x_flat, res_flat, norm_weight, gemv_weight, output,
        N=N, K=K, eps=eps,
        BLOCK_N=BLOCK_N,
        num_warps=2,
    )
    return output
