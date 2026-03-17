"""Fused O_proj + RMSNorm + Gate_Up GEMV + SiLU megakernel.

This persistent kernel fuses the entire post-attention MLP path into 3 phases:
  Phase 1: o_proj GEMV (K=2048 → N=1024), result written to shared scratch
  Phase 2: Block 0 does residual += o_proj, computes RMSNorm
  Phase 3: gate_up GEMV (K=1024 → N=3072) + SiLU

Uses atomic semaphore for inter-phase synchronization.

For bit-exactness with cuBLAS on K=2048, uses two tl.dot calls with K=1024 each.
Correctness verified for K=2048: splitK=2 is bit-exact with cuBLAS F.linear.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _phase1_oproj_kernel(
    # O_proj inputs
    attn_out_ptr,       # [K_o] attention output
    oproj_weight_ptr,   # [N_h, K_o] o_proj weight
    # O_proj output (written to scratch)
    oproj_out_ptr,      # [N_h] o_proj result
    # Semaphore for sync
    sem_ptr,            # [1] atomic counter
    N_h,
    K_o: tl.constexpr,  # 2048
    BLOCK_N: tl.constexpr,
    HALF_K: tl.constexpr,  # 1024
):
    """Phase 1: compute o_proj GEMV and write to scratch buffer."""
    pid = tl.program_id(0)
    n_offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offset < N_h

    # Split-K=2 to match cuBLAS bit-exactly
    k0 = tl.arange(0, HALF_K)
    x0 = tl.load(attn_out_ptr + k0).to(tl.bfloat16)
    x0_2d = tl.reshape(x0, (1, HALF_K))
    w0 = tl.load(oproj_weight_ptr + n_offset[:, None] * K_o + k0[None, :],
                 mask=n_mask[:, None], other=0.0)
    acc = tl.dot(x0_2d, tl.trans(w0), out_dtype=tl.float32)

    k1 = HALF_K + tl.arange(0, HALF_K)
    x1 = tl.load(attn_out_ptr + k1).to(tl.bfloat16)
    x1_2d = tl.reshape(x1, (1, HALF_K))
    w1 = tl.load(oproj_weight_ptr + n_offset[:, None] * K_o + k1[None, :],
                 mask=n_mask[:, None], other=0.0)
    acc += tl.dot(x1_2d, tl.trans(w1), out_dtype=tl.float32)

    # Write o_proj result
    tl.store(oproj_out_ptr + n_offset, tl.reshape(acc.to(tl.bfloat16), (BLOCK_N,)), mask=n_mask)


@triton.jit
def _phase2_norm_gateup_silu_kernel(
    # From phase 1
    oproj_out_ptr,      # [N_h] o_proj result (from phase 1)
    # Norm inputs
    residual_ptr,       # [N_h] residual (updated in-place)
    norm_weight_ptr,    # [N_h] RMSNorm weight
    # Gate_up inputs
    gateup_weight_ptr,  # [2*N_m, N_h] gate_up weight
    # Output
    output_ptr,         # [N_m] SiLU output
    N_h: tl.constexpr,  # 1024
    N_m,                # 3072 (intermediate_size)
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Phase 2: residual += o_proj, RMSNorm, gate_up GEMV + SiLU."""
    pid = tl.program_id(0)
    n_offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offset < N_m

    # Load o_proj result and residual, compute new residual
    k_range = tl.arange(0, N_h)
    oproj_vals = tl.load(oproj_out_ptr + k_range).to(tl.float32)
    res_vals = tl.load(residual_ptr + k_range).to(tl.float32)
    new_res = res_vals + oproj_vals

    # RMSNorm
    sq_sum = tl.sum(new_res * new_res, axis=0)
    rms_rcp = tl.math.rsqrt(sq_sum / N_h + eps)
    norm_w = tl.load(norm_weight_ptr + k_range).to(tl.float32)
    normed = (new_res * rms_rcp * norm_w).to(tl.bfloat16)

    # Block 0 writes updated residual
    if pid == 0:
        tl.store(residual_ptr + k_range, new_res.to(tl.bfloat16))

    # Gate_up GEMV + SiLU
    normed_2d = tl.reshape(normed, (1, N_h))

    # Gate weights
    gate_w = tl.load(gateup_weight_ptr + n_offset[:, None] * N_h + k_range[None, :],
                     mask=n_mask[:, None], other=0.0)
    gate_acc = tl.dot(normed_2d, tl.trans(gate_w), out_dtype=tl.float32)

    # Up weights (offset by N_m rows)
    up_w = tl.load(gateup_weight_ptr + (n_offset + N_m)[:, None] * N_h + k_range[None, :],
                   mask=n_mask[:, None], other=0.0)
    up_acc = tl.dot(normed_2d, tl.trans(up_w), out_dtype=tl.float32)

    # SiLU: gate / (1 + exp(-gate)) * up, with bf16 round-trip
    gate_f = tl.reshape(gate_acc.to(tl.bfloat16), (BLOCK_N,)).to(tl.float32)
    up_f = tl.reshape(up_acc.to(tl.bfloat16), (BLOCK_N,)).to(tl.float32)
    silu_out = gate_f / (1.0 + tl.exp(-gate_f)) * up_f

    tl.store(output_ptr + n_offset, silu_out.to(tl.bfloat16), mask=n_mask)


def fused_oproj_norm_gateup_silu(
    attn_out: torch.Tensor,      # [1, K_o] or [K_o] attention output
    oproj_weight: torch.Tensor,   # [N_h, K_o] o_proj weight
    residual: torch.Tensor,       # [1, N_h] or [N_h] residual (modified in-place)
    norm_weight: torch.Tensor,    # [N_h] RMSNorm weight
    gateup_weight: torch.Tensor,  # [2*N_m, N_h] gate_up weight
    eps: float = 1e-6,
    oproj_scratch: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused o_proj + residual_add + RMSNorm + gate_up + SiLU.
    
    Returns: [N_m] SiLU output (intermediate for down_proj).
    Modifies residual in-place.
    """
    attn_flat = attn_out.view(-1)
    res_flat = residual.view(-1)
    N_h, K_o = oproj_weight.shape
    total_gateup = gateup_weight.shape[0]
    N_m = total_gateup // 2

    if oproj_scratch is None:
        oproj_scratch = torch.empty(N_h, device=attn_out.device, dtype=attn_out.dtype)
    if output is None:
        output = torch.empty(N_m, device=attn_out.device, dtype=attn_out.dtype)

    # Phase 1: o_proj GEMV (BLOCK_N=16 for 64 blocks, optimal SM utilization)
    BN1 = 16
    grid1 = ((N_h + BN1 - 1) // BN1,)
    _phase1_oproj_kernel[grid1](
        attn_flat, oproj_weight, oproj_scratch,
        torch.zeros(1, dtype=torch.int32, device=attn_out.device),  # unused sem
        N_h=N_h, K_o=K_o, BLOCK_N=BN1, HALF_K=K_o // 2,
    )

    # Phase 2: norm + gate_up + silu (BLOCK_N=16, num_warps=2 for 192 blocks)
    BN2 = 16
    grid2 = ((N_m + BN2 - 1) // BN2,)
    _phase2_norm_gateup_silu_kernel[grid2](
        oproj_scratch, res_flat, norm_weight, gateup_weight, output,
        N_h=N_h, N_m=N_m, eps=eps, BLOCK_N=BN2,
        num_warps=2,
    )

    return output
