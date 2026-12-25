"""Symmetric INT8 per-channel quantization for Linear weights.

The project's convention is weight shape (out_features, in_features):
INT8-PC computes one scale per output channel (dim=0 reduction).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

INT8_SYMMETRIC_QMAX = 127


@dataclass(frozen=True)
class Int8PerChannelResult:
    w_hat: torch.Tensor
    q_int8: torch.Tensor
    scales: torch.Tensor
    absmax_per_channel: torch.Tensor
    dim: int

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "num_channels": int(self.scales.numel()),
            "scales": self.scales.detach().cpu().tolist(),
            "absmax_per_channel": self.absmax_per_channel.detach().cpu().tolist(),
            "qmin": -INT8_SYMMETRIC_QMAX,
            "qmax": INT8_SYMMETRIC_QMAX,
        }


def quantize_int8_per_channel(
    weight: torch.Tensor,
    *,
    dim: int = 0,
    qmax: int = INT8_SYMMETRIC_QMAX,
) -> Int8PerChannelResult:
    """Fake-quantize a tensor with independent symmetric scales along ``dim``.

    For Linear weights, ``dim=0`` means one scale for each output feature.
    ``dim=1`` is exposed only as the deliberately wrong-axis control.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D weight tensor, got {tuple(weight.shape)}")
    if weight.numel() == 0:
        raise ValueError("Cannot quantize an empty tensor")
    if dim not in (0, 1):
        raise ValueError("dim must be 0 or 1")
    if not 1 <= qmax <= 127:
        raise ValueError("qmax must be in [1, 127]")

    w = weight.detach().to(torch.float32)
    reduce_dims = (1,) if dim == 0 else (0,)
    absmax = w.abs().amax(dim=reduce_dims)
    scales = absmax / float(qmax)
    scale_view = scales.unsqueeze(1) if dim == 0 else scales.unsqueeze(0)
    safe_scale = torch.where(scale_view == 0, torch.ones_like(scale_view), scale_view)
    q = torch.round(w / safe_scale).clamp(-qmax, qmax).to(torch.int8)
    q = torch.where(scale_view == 0, torch.zeros_like(q), q)
    reconstructed = q.to(torch.float32) * scale_view
    return Int8PerChannelResult(
        w_hat=reconstructed.to(dtype=weight.dtype),
        q_int8=q,
        scales=scales,
        absmax_per_channel=absmax,
        dim=dim,
    )


def apply_int8_pc_weight_only(
    model: nn.Module,
    *,
    layer_names: set[str] | None = None,
    dim: int = 0,
    qmax: int = INT8_SYMMETRIC_QMAX,
) -> tuple[nn.Module, dict[str, dict[str, Any]]]:
    """Apply per-channel fake quantization to Linear weights on a cloned model."""
    quantized_model = deepcopy(model)
    metadata: dict[str, dict[str, Any]] = {}
    for name, module in quantized_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if layer_names is not None and name not in layer_names:
            continue
        result = quantize_int8_per_channel(
            module.weight.detach().clone(), dim=dim, qmax=qmax
        )
        with torch.no_grad():
            module.weight.copy_(
                result.w_hat.to(
                    device=module.weight.device, dtype=module.weight.dtype
                )
            )
        metadata[name] = result.to_metadata_dict()
    return quantized_model, metadata


def apply_int8_pc_axis1_weight_only(
    model: nn.Module, *, layer_names: set[str] | None = None,
    qmax: int = INT8_SYMMETRIC_QMAX,
) -> tuple[nn.Module, dict[str, dict[str, Any]]]:
    """Wrong-axis control: one scale per input column (dim=1)."""
    return apply_int8_pc_weight_only(model, layer_names=layer_names, dim=1, qmax=qmax)
