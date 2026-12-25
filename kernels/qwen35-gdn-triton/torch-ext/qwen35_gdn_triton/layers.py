"""Stateless Hub `kernels` layer definitions for `qwen35_gdn_triton`.

Every class here obeys `kernels`'s strict `_validate_layer` contract:
  1. Subclass of `nn.Module` with NO custom `__init__` or extra attributes/methods.
  2. Exact `forward` signature parity with the target `transformers` layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops import (
    fused_rmsnorm_gated,
    fused_rmsnorm_zero_centered,
    gdn_forward,
)


class RMSNormZeroCentered(nn.Module):
    has_backward = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm_zero_centered(x, self.weight, self.eps)


class RMSNormGated(nn.Module):
    has_backward = False

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm_gated(hidden_states, gate, self.weight, self.variance_epsilon)


class Qwen3_5GatedDeltaNet(nn.Module):
    has_backward = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return gdn_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)


__all__ = [
    "Qwen3_5GatedDeltaNet",
    "RMSNormGated",
    "RMSNormZeroCentered",
]
