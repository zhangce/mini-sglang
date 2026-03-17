from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List  # noqa: F811

import torch
from minisgl.core import Batch, Req, get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import init_logger
from tqdm import tqdm

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend
    from minisgl.models import BaseLLMModel

logger = init_logger(__name__)


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    logits: torch.Tensor
    # Sampling buffers for captured sampling graph
    temperatures: torch.Tensor
    next_tokens: torch.Tensor

    @classmethod
    def init(cls, bs: int, vocab_size: int, device: torch.device) -> GraphCaptureBuffer:
        return GraphCaptureBuffer(
            input_ids=torch.zeros(bs, dtype=torch.int32, device=device),
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),
            positions=torch.zeros(bs, dtype=torch.int32, device=device),
            logits=torch.empty(bs, vocab_size, dtype=torch.float32, device=device),
            temperatures=torch.ones(bs, dtype=torch.float32, device=device),
            next_tokens=torch.zeros(bs, dtype=torch.int32, device=device),
        )

    def set_batch(self, batch: Batch) -> None:
        _slice = slice(batch.padded_size)
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]

    def copy_from(self, batch: Batch) -> None:
        _slice = slice(batch.padded_size)
        self.input_ids[_slice] = batch.input_ids
        self.out_loc[_slice] = batch.out_loc
        self.positions[_slice] = batch.positions


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    if cuda_graph_max_bs == 1:
        return [1]

    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))


def mem_GB(size: int) -> str:
    return f"{size / (1024**3):.2f} GiB"


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


class GraphRunner:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        dummy_req: Req,
    ) -> None:
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        self.attn_backend = attn_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.stream = stream
        self.device = device
        self._capture_graphs(max_seq_len, vocab_size, model)

    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel):
        # Double-buffered: two graph maps for parity 0 and 1
        self.graph_maps: List[Dict[int, torch.cuda.CUDAGraph]] = [{}, {}]
        self.graph_map = self.graph_maps[0]  # backward compat
        if self.max_graph_bs == 0:
            return logger.info_rank0("CUDA graph is disabled.")

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)

        # Save RNG state before graph capture to ensure deterministic sampling
        # regardless of Triton JIT compilation cache state
        saved_cuda_rng = torch.cuda.get_rng_state(self.device)
        saved_cpu_rng = torch.random.get_rng_state()

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")

        self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)

        pbar = tqdm(
            sorted(self.graph_bs_list, reverse=True),
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        pool = None
        for bs in pbar:
            free_memory = get_free_memory(self.device)
            pbar.desc = f"Capturing graphs: bs = {bs:<3} | avail_mem = {mem_GB(free_memory)}"
            pbar.refresh()
            # Capture two graphs per BS for double-buffering
            for parity in range(2):
                batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
                batch.padded_reqs = batch.reqs
                self.attn_backend.prepare_for_capture(batch, parity=parity)
                self.buffer.set_batch(batch)
                graph = torch.cuda.CUDAGraph()
                with get_global_ctx().forward_batch(batch):
                    self.buffer.logits[:bs] = model.forward()
                    with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                        self.buffer.logits[:bs] = model.forward()
                if pool is None:
                    pool = graph.pool()  # reuse cuda graph handle to reduce memory
                self.graph_maps[parity][bs] = graph

        self.sampling_graphs: Dict[int, torch.cuda.CUDAGraph] = {}

        # Warmup graph replays to pre-warm GPU caches
        for parity in range(2):
            for bs in self.graph_bs_list:
                if bs in self.graph_maps[parity]:
                    for _ in range(5):
                        self.graph_maps[parity][bs].replay()
        torch.cuda.synchronize(self.device)

        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")

        # Restore RNG state after graph capture to ensure deterministic sampling
        torch.cuda.set_rng_state(saved_cuda_rng, self.device)
        torch.random.set_rng_state(saved_cpu_rng)

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return batch.is_decode and batch.size <= self.max_graph_bs

    def prepare_plan(self, batch: Batch) -> None:
        """Call plan() on the scheduler stream before engine forward.
        Uses double-buffered wrappers to avoid race conditions."""
        parity = self.attn_backend.get_graph_parity()
        self.attn_backend.prepare_plan_double_buffered(batch, parity)

    def replay(self, batch: Batch, plan_already_done: bool = False) -> torch.Tensor:
        """Replay the CUDA graph."""
        assert self.can_use_cuda_graph(batch)
        self.buffer.copy_from(batch)
        parity = self.attn_backend.get_graph_parity()
        if not plan_already_done:
            self.attn_backend.prepare_plan_double_buffered(batch, parity)
        g = self.graph_maps[parity][batch.padded_size]
        g.replay()
        self.attn_backend.advance_graph_parity()
        return self.buffer.logits[: batch.size]

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        del self.graph_maps
        gc.collect()
