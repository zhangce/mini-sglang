from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from minisgl.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from minisgl.core import Batch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


_fi_softmax = None
_fi_sample = None
_fi_topk_sample = None
_fi_topp_sample = None
_fi_topkp_sample = None
_USE_PDL = None


def _init_sampling():
    global _fi_softmax, _fi_sample, _fi_topk_sample, _fi_topp_sample, _fi_topkp_sample, _USE_PDL
    if _fi_softmax is not None:
        return
    import flashinfer.sampling as _fi_sampling
    _fi_softmax = _fi_sampling.softmax
    _fi_sample = _fi_sampling.sampling_from_probs
    _fi_topk_sample = _fi_sampling.top_k_sampling_from_probs
    _fi_topp_sample = _fi_sampling.top_p_sampling_from_probs
    _fi_topkp_sample = _fi_sampling.top_k_top_p_sampling_from_probs
    _USE_PDL = is_sm90_supported()


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    _init_sampling()
    probs = _fi_softmax(logits, temperatures, enable_pdl=_USE_PDL)
    if top_k is None and top_p is None:
        return _fi_sample(probs)

    if top_p is None:
        return _fi_topk_sample(probs, top_k)

    if top_k is None:
        return _fi_topp_sample(probs, top_p)

    return _fi_topkp_sample(probs, top_k, top_p)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def __post_init__(self):
        self._cached_args: BatchSamplingArgs | None = None
        self._cached_key: tuple | None = None

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6
        ts = tuple(max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params)
        top_ks = tuple(p.top_k if p.top_k >= 1 else self.vocab_size for p in params)
        top_ps = tuple(min(max(p.top_p, MIN_P), 1.0) for p in params)

        cache_key = (ts, top_ks, top_ps)
        if self._cached_key == cache_key and self._cached_args is not None:
            return self._cached_args

        temperatures = make_device_tensor(list(ts), torch.float32, self.device)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(list(top_ks), torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(list(top_ps), torch.float32, self.device)
        args = BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p)
        self._cached_key = cache_key
        self._cached_args = args
        return args

    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        if args.temperatures is None:  # greedy sampling
            return torch.argmax(logits, dim=-1)
        return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)
