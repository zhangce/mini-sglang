"""Fused QK RMSNorm + RoPE kernel.

Replaces 3 separate kernel calls (Q RMSNorm + K RMSNorm + RoPE) with 2.
Bit-exact with FlashInfer's separate QKRMSNorm + RoPE.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_norm_rope_kernel(
    X_ptr, W_ptr, CS_ptr, POS_ptr,
    x_batch_stride, cs_pos_stride,
    num_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    eps: tl.constexpr,
):
    """Process heads: RMSNorm + RoPE in-place. One program per head."""
    pid = tl.program_id(0)
    batch_idx = pid // num_heads
    head_idx = pid % num_heads

    base_ptr = X_ptr + batch_idx * x_batch_stride + head_idx * HEAD_DIM
    pos = tl.load(POS_ptr + batch_idx)

    HALF: tl.constexpr = HEAD_DIM // 2
    offs = tl.arange(0, HEAD_DIM)
    half_offs = tl.arange(0, HALF)

    # Load full head for accurate RMS computation
    x_full = tl.load(base_ptr + offs).to(tl.float32)
    sq_sum = tl.sum(x_full * x_full, axis=0)
    rrms = tl.rsqrt(sq_sum / HEAD_DIM + eps)

    # Load halves separately for norm + RoPE
    x_lo = tl.load(base_ptr + half_offs).to(tl.float32)
    x_hi = tl.load(base_ptr + HALF + half_offs).to(tl.float32)
    w_lo = tl.load(W_ptr + half_offs).to(tl.float32)
    w_hi = tl.load(W_ptr + HALF + half_offs).to(tl.float32)

    # Normalize and round to bf16 (matching FlashInfer's intermediate precision)
    normed_lo = (x_lo * rrms * w_lo).to(tl.bfloat16).to(tl.float32)
    normed_hi = (x_hi * rrms * w_hi).to(tl.bfloat16).to(tl.float32)

    # Apply RoPE
    cs_base = pos * cs_pos_stride
    cos = tl.load(CS_ptr + cs_base + half_offs).to(tl.float32)
    sin = tl.load(CS_ptr + cs_base + HALF + half_offs).to(tl.float32)

    out_lo = normed_lo * cos - normed_hi * sin
    out_hi = normed_hi * cos + normed_lo * sin

    tl.store(base_ptr + half_offs, out_lo.to(tl.bfloat16))
    tl.store(base_ptr + HALF + half_offs, out_hi.to(tl.bfloat16))


def fused_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    head_dim: int,
    eps: float = 1e-6,
):
    """Apply fused QK RMSNorm + RoPE in-place. Bit-exact with FlashInfer."""
    bs = q.shape[0]
    _fused_norm_rope_kernel[(bs * num_q_heads,)](
        q, q_weight, cos_sin_cache, positions,
        q.stride(0), cos_sin_cache.stride(0),
        num_heads=num_q_heads,
        HEAD_DIM=head_dim,
        eps=eps,
    )
    _fused_norm_rope_kernel[(bs * num_k_heads,)](
        k, k_weight, cos_sin_cache, positions,
        k.stride(0), cos_sin_cache.stride(0),
        num_heads=num_k_heads,
        HEAD_DIM=head_dim,
        eps=eps,
    )
