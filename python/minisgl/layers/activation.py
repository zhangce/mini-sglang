from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_PDL_ENABLED: bool | None = None


def _get_pdl() -> bool:
    global _PDL_ENABLED
    if _PDL_ENABLED is None:
        from minisgl.utils import is_sm90_supported
        _PDL_ENABLED = is_sm90_supported()
    return _PDL_ENABLED


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    from flashinfer import silu_and_mul

    return silu_and_mul(x, out=out, enable_pdl=_get_pdl())


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    from flashinfer import gelu_and_mul

    return gelu_and_mul(x, out=out)


__all__ = ["silu_and_mul", "gelu_and_mul"]
