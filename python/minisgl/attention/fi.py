from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Dict, List, Literal

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.env import ENV
from minisgl.utils import div_even, init_logger

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    )
    from minisgl.models import ModelConfig


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << math.ceil(math.log2(n))


logger = init_logger(__name__)


@dataclass
class FICaptureData(BaseCaptureData):
    @property
    def one_tensor(self) -> torch.Tensor:
        return self.seq_lens

    @property
    def indices(self) -> torch.Tensor:
        return self.page_table


@dataclass
class FIMetadata(BaseAttnMetadata):
    # fmt: off
    cu_seqlens_q_cpu:   torch.Tensor  # on cpu
    cu_seqlens_k_cpu:   torch.Tensor  # on cpu
    cu_seqlens_q_gpu:   torch.Tensor  # on gpu
    indices:            torch.Tensor  # on gpu
    last_page_len_cpu:  torch.Tensor  # on cpu
    num_qo_heads:       int
    num_kv_heads:       int
    head_dim:           int
    page_size:          Literal[1] # currently only support page_size=1
    pos_encoding_mode:  str
    seq_lens_cpu:       torch.Tensor  # on cpu
    dtype:              torch.dtype
    wrapper:            BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper
    initialized:        bool = False
    # fmt: on

    def __post_init__(self) -> None:
        assert self.page_size == 1, "Currently only page_size=1 is supported."
        assert (
            self.cu_seqlens_k_cpu.is_cpu
            and self.cu_seqlens_q_cpu.is_cpu
            and self.cu_seqlens_q_gpu.is_cuda
            and self.indices.is_cuda
            and self.last_page_len_cpu.is_cpu
            and self.seq_lens_cpu.is_cpu
        )

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class FlashInferBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        self.float_workspace_buffer = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            backend="fa2",  # flashinfer fa3 is slow, use fa2 instead
        )
        self.decode_wrappers = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            use_tensor_cores=self.use_tensor_cores,
            kv_layout="NHD",
            backend="fa2",  # flashinfer fa3 is slow, use fa2 instead
        )

        # NOTE: some hack to reuse the int_workspace_buffer
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer
        self.decode_wrappers._int_workspace_buffer = self.int_workspace_buffer

        # initialize some data members
        tp_size = get_tp_info().size
        self.qo_head_local = div_even(self.config.num_qo_heads, tp_size)
        self.kv_head_local = div_even(self.config.num_kv_heads, tp_size, allow_replicate=True)

        self.cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32, pin_memory=True)

        # Pre-allocated tensors for fast BS=1 decode metadata
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
        self._decode_cu_seqlens_q_cpu = torch.arange(0, 2, **CPU_KWARGS)  # [0, 1]
        self._decode_cu_seqlens_k_cpu = torch.zeros(2, **CPU_KWARGS)  # [0, seq_len]
        self._decode_seq_len_cpu = torch.zeros(1, **CPU_KWARGS)
        self._decode_ones_cpu = torch.ones(1, **CPU_KWARGS)
        self._decode_cu_seqlens_q_gpu = self._decode_cu_seqlens_q_cpu.to(self.device)

        # for cuda graph -- double-buffered for pipeline overlap
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        # Two sets of wrappers for double-buffering (parity 0 and 1)
        self.graph_wrappers_db: List[Dict[int, CUDAGraphBatchDecodeWithPagedKVCacheWrapper]] = [{}, {}]
        self.capture_db: List[FICaptureData | None] = [None, None]
        # Separate workspace buffers for parity 1 to avoid race conditions
        # between plan() on scheduler stream and graph replay on engine stream
        self.float_workspace_buffer_alt = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.int_workspace_buffer_alt = torch.empty_like(self.int_workspace_buffer)
        # Keep backward compat alias
        self.graph_wrappers = self.graph_wrappers_db[0]
        self.capture: FICaptureData | None = None
        self._graph_parity = 0  # alternates 0/1 each decode step
        self.last_event = torch.cuda.Event()
        self.last_event.record()

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:
        if metadata.initialized:
            return

        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        metadata.initialized = True
        # For CUDA graph decode replay, skip the event sync since the previous
        # plan's H2D copy has had time to complete during GPU execution.
        # Only sync for non-graph paths (prefill).
        if not isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):
            self.last_event.synchronize()
        if isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):
            metadata.wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu,
                indices=metadata.indices,
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                data_type=metadata.dtype,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
            )
        else:
            metadata.wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,
                paged_kv_indices=metadata.indices,
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim_qk=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
                causal=True,
            )
        self.last_event.record()

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:
        if bs <= len(self.cached_ones_cpu):
            return self.cached_ones_cpu[:bs]
        # padding to next pow of 2
        next_len = _next_power_of_2(bs)
        self.cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)
        return self.cached_ones_cpu[:bs]

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch,
        skip_kv_store: bool = False,
    ) -> torch.Tensor:
        def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:  # treat page = 1
            return cache.view(-1, 1, cache.shape[2], cache.shape[3])

        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        self._initialize_metadata_once(metadata)
        if not skip_kv_store:
            self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))
        kv_cache = (_flatten_cache(kv_cache[0]), _flatten_cache(kv_cache[1]))
        return metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        padded_size = len(reqs)

        # Fast path for BS=1 decode (avoid tensor allocation overhead)
        if padded_size == 1 and batch.is_decode:
            req = reqs[0]
            seq_len = req.device_len
            self._decode_cu_seqlens_k_cpu[1] = seq_len
            self._decode_seq_len_cpu[0] = seq_len
            page_table = get_global_ctx().page_table
            batch.attn_metadata = FIMetadata(
                cu_seqlens_q_cpu=self._decode_cu_seqlens_q_cpu,
                cu_seqlens_k_cpu=self._decode_cu_seqlens_k_cpu,
                cu_seqlens_q_gpu=self._decode_cu_seqlens_q_gpu,
                indices=page_table[req.table_idx, :seq_len],
                last_page_len_cpu=self._decode_ones_cpu,
                num_qo_heads=self.qo_head_local,
                num_kv_heads=self.kv_head_local,
                head_dim=self.config.head_dim,
                page_size=1,
                pos_encoding_mode="NONE",
                seq_lens_cpu=self._decode_seq_len_cpu,
                dtype=self.kvcache.dtype,
                wrapper=self.decode_wrappers,
            )
            return

        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.device
        seq_len_cpu = torch.tensor(seqlens_k, **CPU_KWARGS)
        cu_seqlens_k_cpu = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        if max_seqlen_q == 1:  # decode with all extend_len = 1
            cu_seqlens_q_cpu = torch.arange(0, padded_size + 1, **CPU_KWARGS)
        elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
            cu_seqlens_q_cpu = cu_seqlens_k_cpu
        else:  # normal extend prefill, with partial cache hit
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)

        page_table = get_global_ctx().page_table
        batch.attn_metadata = FIMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(device, non_blocking=True),
            indices=torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs]),
            last_page_len_cpu=self._get_ones_cpu(padded_size),
            num_qo_heads=self.qo_head_local,
            num_kv_heads=self.kv_head_local,
            head_dim=self.config.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=seq_len_cpu,
            dtype=self.kvcache.dtype,
            wrapper=self.decode_wrappers if batch.is_decode else self.prefill_wrapper,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        assert self.capture_db[0] is None, "Capture already initialized."
        max_bs = max(bs_list)
        # Create two sets of capture data for double-buffering
        for p in range(2):
            capture = FICaptureData.create(max_bs, max_seq_len, self.kvcache.device)
            capture.page_table = capture.page_table.view(-1)  # use 1D as ragged indices
            self.capture_db[p] = capture
        self.max_graph_bs = max_bs
        self.capture = self.capture_db[0]  # backward compat
        self.capture_bs = sorted(bs_list)

    @cached_property
    def use_tensor_cores(self) -> bool:
        if (overriden_value := ENV.FLASHINFER_USE_TENSOR_CORES.value) is not None:
            logger.warning(f"Overriding FlashInfer tensor core usage to {overriden_value}")
            return overriden_value
        GQA = self.config.num_qo_heads // self.config.num_kv_heads
        return GQA >= 4

    def prepare_for_capture(self, batch: Batch, parity: int = 0) -> None:
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

        bs = batch.size
        capture = self.capture_db[parity]
        assert bs in self.capture_bs and capture is not None
        # Use separate workspace buffers for each parity to avoid race conditions
        float_ws = self.float_workspace_buffer if parity == 0 else self.float_workspace_buffer_alt
        int_ws = self.int_workspace_buffer if parity == 0 else self.int_workspace_buffer_alt
        wrapper = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            float_ws,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            indptr_buffer=capture.cu_seqlens_k[: bs + 1],
            indices_buffer=capture.indices,
            last_page_len_buffer=capture.one_tensor[:bs],
        )
        wrapper._backend = "fa2"
        wrapper._int_workspace_buffer = int_ws
        self.graph_wrappers_db[parity][bs] = wrapper
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        metadata.wrapper = wrapper
        self._initialize_metadata_once(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        """Legacy single-buffer replay (used when double-buffering is not active)."""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture_db[0] is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers_db[0][bs]
        self._initialize_metadata_once(metadata)

    def prepare_plan_double_buffered(self, batch: Batch, parity: int) -> None:
        """Do plan() for the given parity. Called on scheduler stream to overlap with GPU."""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture_db[parity] is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers_db[parity][bs]
        self._initialize_metadata_once(metadata)

    def get_graph_parity(self) -> int:
        return self._graph_parity

    def advance_graph_parity(self) -> None:
        self._graph_parity = 1 - self._graph_parity
