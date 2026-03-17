from typing import Tuple

import torch
from .base import BaseOP

_PDL_ENABLED: bool | None = None


def _get_pdl_enabled() -> bool:
    global _PDL_ENABLED
    if _PDL_ENABLED is None:
        from minisgl.utils import is_sm90_supported
        _PDL_ENABLED = is_sm90_supported()
    return _PDL_ENABLED


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rmsnorm(x, self.weight, self.eps, enable_pdl=_get_pdl_enabled())

    def forward_inplace(self, x: torch.Tensor) -> None:
        self.rmsnorm(x, self.weight, self.eps, out=x, enable_pdl=_get_pdl_enabled())


class RMSNormFused(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import fused_add_rmsnorm, rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm
        self.fused_add_rmsnorm = fused_add_rmsnorm

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rmsnorm(x, self.weight, self.eps, enable_pdl=_get_pdl_enabled()), x
        self.fused_add_rmsnorm(x, residual, self.weight, self.eps, enable_pdl=_get_pdl_enabled())
        return x, residual
