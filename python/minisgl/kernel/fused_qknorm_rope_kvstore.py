"""Fused QK RMSNorm + RoPE + KV Store kernel.

Replaces 4 kernel calls per layer (q_norm, k_norm, RoPE, kv_store) with 1.
Bit-exact with FlashInfer's QKRMSNormKernel + apply_rope_with_cos_sin_cache_inplace + store_kv.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from .utils import load_jit

if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module


@functools.cache
def _jit_fused_qknorm_rope_kvstore_module() -> Module:
    return load_jit(
        "fused_qknorm_rope_kvstore",
        cuda_files=["fused_qknorm_rope_kvstore.cu"],
        cuda_wrappers=[("launch", "FusedQKNormRoPEKVStore<>::run")],
    )


def fused_qknorm_rope_kvstore(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """Fused QK RMSNorm + RoPE + KV Store, applied inplace."""
    module = _jit_fused_qknorm_rope_kvstore_module()
    module.launch(q, k, w_q, w_k, cos_sin_cache, positions, v, k_cache, v_cache, out_loc, eps)
