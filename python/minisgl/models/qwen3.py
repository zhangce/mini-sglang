from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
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
        else:
            residual = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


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
