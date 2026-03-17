from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .utils import GatedMLP as Qwen3MLP
from .utils import RopeAttn as Qwen3Attn

if TYPE_CHECKING:
    from .config import ModelConfig


class Qwen3DecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = Qwen3Attn(config, layer_id, has_qk_norm=True)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self._layer_id = layer_id
        self._hidden_size = config.hidden_size
        self._eps = config.rms_norm_eps

        # Pre-import fused kernels to avoid Python import overhead per call
        from minisgl.kernel.triton.fused_norm_gemv import fused_norm_gemv
        from minisgl.kernel.triton.fused_norm_gemv_silu import fused_norm_gemv_silu
        self._fused_norm_gemv = fused_norm_gemv
        self._fused_norm_gemv_silu = fused_norm_gemv_silu

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_tokens = x.shape[0]
        if num_tokens == 1 and residual is not None:
            return self._fused_forward(x, residual)
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual

    def _init_transposed_weights(self):
        """Pre-transpose weights for torch.mm (10-11% faster than F.linear for M=1)."""
        self._o_proj_wt = self.self_attn.o_proj.weight.t().contiguous()
        self._down_proj_wt = self.mlp.down_proj.weight.t().contiguous()
        # Pre-allocate o_proj output buffer for Triton kernel
        N_h = self.self_attn.o_proj.weight.shape[0]
        self._oproj_buf = torch.empty(N_h, device=self.self_attn.o_proj.weight.device,
                                       dtype=self.self_attn.o_proj.weight.dtype)

    def _fused_forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Lazily init transposed weights on first call
        if not hasattr(self, '_o_proj_wt'):
            self._init_transposed_weights()

        # Fused input_norm + QKV GEMV (K=1024, exact match)
        qkv = self._fused_norm_gemv(
            x, residual,
            self.input_layernorm.weight,
            self.self_attn.qkv_proj.weight,
            eps=self._eps,
        )
        # Attention (QK norm + RoPE + attention)
        o = self.self_attn.attn.forward(qkv.unsqueeze(0))
        # O_proj - torch.mm with pre-transposed weight (faster than F.linear for M=1)
        x = torch.mm(o, self._o_proj_wt)

        # Fused post_attn_norm + gate_up GEMV + silu_mul (K=1024, exact match)
        mlp_mid = self._fused_norm_gemv_silu(
            x, residual,
            self.post_attention_layernorm.weight,
            self.mlp.gate_up_proj.weight,
            eps=self._eps,
        )
        # Down projection - torch.mm with pre-transposed weight
        x = torch.mm(mlp_mid.unsqueeze(0), self._down_proj_wt)

        return x, residual


class Qwen3Model(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [Qwen3DecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self._hidden_size = config.hidden_size
        self._zero_residual: torch.Tensor | None = None

    def _init_prefill_cache(self):
        """Cache references for fast prefill forward to avoid repeated attribute lookups."""
        from flashinfer import fused_add_rmsnorm, rmsnorm, silu_and_mul as fi_silu_and_mul
        from flashinfer import apply_rope_with_cos_sin_cache_inplace
        from minisgl.kernel import store_cache
        from minisgl.utils import is_sm90_supported
        try:
            from sgl_kernel.flash_attn import flash_attn_with_kvcache
            self._flash_attn = flash_attn_with_kvcache
        except ImportError:
            self._flash_attn = None

        self._prefill_cached = True
        self._fi_rmsnorm = rmsnorm
        self._fi_fused_add_rmsnorm = fused_add_rmsnorm
        self._fi_silu_and_mul = fi_silu_and_mul
        self._fi_apply_rope = apply_rope_with_cos_sin_cache_inplace
        self._store_cache = store_cache
        self._pdl = is_sm90_supported()

        # Pre-extract per-layer weight references and constants
        layers = self.layers.op_list
        self._num_layers = len(layers)

        # Attention constants (same across all layers)
        attn0 = layers[0].self_attn.attn
        self._qo_attn_dim = attn0.qo_attn_dim
        self._kv_attn_dim = attn0.kv_attn_dim
        self._num_qo_heads = attn0.num_qo_heads
        self._num_kv_heads = attn0.num_kv_heads
        self._head_dim = attn0.head_dim
        self._cos_sin_cache = attn0.rotary._cos_sin_cache
        # Pre-compute split boundaries for direct slicing (faster than split)
        self._q_end = self._qo_attn_dim
        self._k_end = self._qo_attn_dim + self._kv_attn_dim

        # Per-layer weight references (avoid attribute chains in hot loop)
        self._layer_weights = []
        for layer in layers:
            self._layer_weights.append((
                layer.input_layernorm.weight,     # 0: input_norm_w
                layer.self_attn.qkv_proj.weight,  # 1: qkv_w
                layer.self_attn.attn.q_norm.weight,  # 2: q_norm_w
                layer.self_attn.attn.k_norm.weight,  # 3: k_norm_w
                layer.self_attn.o_proj.weight,     # 4: o_proj_w
                layer.post_attention_layernorm.weight,  # 5: post_norm_w
                layer.mlp.gate_up_proj.weight,     # 6: gate_up_w
                layer.mlp.down_proj.weight,        # 7: down_proj_w
            ))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        num_tokens = x.shape[0]
        if num_tokens == 1:
            # For bs=1 decode, use pre-allocated zero residual so layer 0
            # can also use the fused path
            if self._zero_residual is None:
                self._zero_residual = torch.zeros(
                    1, self._hidden_size, dtype=x.dtype, device=x.device
                )
            self._zero_residual.zero_()
            residual = self._zero_residual
            for layer in self.layers.op_list:
                x, residual = layer.forward(x, residual)
            return self.norm.forward(x, residual)[0]
        else:
            return self._fast_prefill_forward(x)

    def _fast_prefill_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inlined prefill forward to reduce Python dispatch overhead.

        Eliminates ~280 Python function calls (NVTX wrappers, method dispatch,
        wrapper functions) per forward pass. Saves ~1-2ms on prefill.
        """
        if not hasattr(self, '_prefill_cached'):
            self._init_prefill_cache()

        ctx = get_global_ctx()
        batch = ctx.batch
        kvcache = ctx.kv_cache
        attn_backend = ctx.attn_backend
        positions = batch.positions
        out_loc = batch.out_loc
        eps = self.layers.op_list[0]._eps
        storage_shape = kvcache._storage_shape

        # Cached function references (local vars for speed)
        rmsnorm = self._fi_rmsnorm
        fused_add_rmsnorm = self._fi_fused_add_rmsnorm
        fi_silu = self._fi_silu_and_mul
        apply_rope = self._fi_apply_rope
        store_cache_fn = self._store_cache
        head_dim = self._head_dim
        num_qo = self._num_qo_heads
        num_kv = self._num_kv_heads
        qo_dim = self._qo_attn_dim
        q_end = self._q_end
        k_end = self._k_end
        cos_sin = self._cos_sin_cache
        layer_weights = self._layer_weights
        num_layers = self._num_layers
        F_linear = F.linear

        # Get the right attention backend (prefill uses FA, decode uses FI)
        from minisgl.attention.base import HybridBackend
        from minisgl.attention.fa import FAMetadata
        if isinstance(attn_backend, HybridBackend):
            prefill_backend = attn_backend.prefill_backend
        else:
            prefill_backend = attn_backend

        # Check if we can use fully inlined FA path
        fa_attn = self._flash_attn
        metadata = batch.attn_metadata
        use_inlined_fa = (fa_attn is not None and isinstance(metadata, FAMetadata))

        if use_inlined_fa:
            # Pre-extract FA metadata to avoid repeated attribute access
            fa_page_table = metadata.page_table
            fa_cache_seqlens = metadata.cache_seqlens
            fa_cu_seqlens_q = metadata.cu_seqlens_q
            fa_cu_seqlens_k = metadata.cu_seqlens_k
            fa_max_seqlen_q = metadata.max_seqlen_q
            fa_softmax_scale = prefill_backend.scale
            fa_version = prefill_backend.version
            k_buffers = kvcache._k_buffer
            v_buffers = kvcache._v_buffer
            # Pre-compute KV cache views for store_cache (avoid per-layer .view())
            k_cache_views = [k_buffers[i].view(storage_shape) for i in range(num_layers)]
            v_cache_views = [v_buffers[i].view(storage_shape) for i in range(num_layers)]

        # Layer 0: rmsnorm without residual add
        lw = layer_weights[0]
        x_norm = rmsnorm(x, lw[0], eps)
        residual = x
        qkv = F_linear(x_norm, lw[1])
        # Direct slicing instead of split (avoids list creation)
        q = qkv[:, :q_end]
        k = qkv[:, q_end:k_end]
        v = qkv[:, k_end:]
        q_h = q.view(-1, num_qo, head_dim)
        k_h = k.view(-1, num_kv, head_dim)
        rmsnorm(q_h, lw[2], eps, out=q_h)
        rmsnorm(k_h, lw[3], eps, out=k_h)
        apply_rope(positions, q, k, head_dim, cos_sin)
        if use_inlined_fa:
            store_cache_fn(k_cache=k_cache_views[0], v_cache=v_cache_views[0],
                        indices=out_loc, k=k, v=v)
            o = fa_attn(
                q=q_h, k_cache=k_buffers[0], v_cache=v_buffers[0],
                page_table=fa_page_table, cache_seqlens=fa_cache_seqlens,
                cu_seqlens_q=fa_cu_seqlens_q, cu_seqlens_k_new=fa_cu_seqlens_k,
                max_seqlen_q=fa_max_seqlen_q, softmax_scale=fa_softmax_scale,
                causal=True, ver=fa_version,
            )
        else:
            o = prefill_backend.forward(q_h, k, v, 0, batch)
        x = F_linear(o.view(-1, qo_dim), lw[4])
        fused_add_rmsnorm(x, residual, lw[5], eps)
        gate_up = F_linear(x, lw[6])
        mlp_mid = fi_silu(gate_up)
        x = F_linear(mlp_mid, lw[7])

        # Layers 1..N-1: fused_add_rmsnorm path
        for layer_id in range(1, num_layers):
            lw = layer_weights[layer_id]
            fused_add_rmsnorm(x, residual, lw[0], eps)
            qkv = F_linear(x, lw[1])
            q = qkv[:, :q_end]
            k = qkv[:, q_end:k_end]
            v = qkv[:, k_end:]
            q_h = q.view(-1, num_qo, head_dim)
            k_h = k.view(-1, num_kv, head_dim)
            rmsnorm(q_h, lw[2], eps, out=q_h)
            rmsnorm(k_h, lw[3], eps, out=k_h)
            apply_rope(positions, q, k, head_dim, cos_sin)
            if use_inlined_fa:
                store_cache_fn(k_cache=k_cache_views[layer_id], v_cache=v_cache_views[layer_id],
                            indices=out_loc, k=k, v=v)
                o = fa_attn(
                    q=q_h, k_cache=k_buffers[layer_id], v_cache=v_buffers[layer_id],
                    page_table=fa_page_table, cache_seqlens=fa_cache_seqlens,
                    cu_seqlens_q=fa_cu_seqlens_q, cu_seqlens_k_new=fa_cu_seqlens_k,
                    max_seqlen_q=fa_max_seqlen_q, softmax_scale=fa_softmax_scale,
                    causal=True, ver=fa_version,
                )
            else:
                o = prefill_backend.forward(q_h, k, v, layer_id, batch)
            x = F_linear(o.view(-1, qo_dim), lw[4])
            fused_add_rmsnorm(x, residual, lw[5], eps)
            gate_up = F_linear(x, lw[6])
            mlp_mid = fi_silu(gate_up)
            x = F_linear(mlp_mid, lw[7])

        # Final norm
        fused_add_rmsnorm(x, residual, self.norm.weight, eps)
        return x


class Qwen3ForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["Qwen3ForCausalLM"]
