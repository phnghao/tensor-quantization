"""Quantization methods: unified FP16 re-export, symmetric INT8-PT, and INT8-PT-clip."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from a2q.fp16 import apply_fp16_weight_only, fake_quantize_fp16_tensor
from a2q.model_io import clone_model, get_linear_weight, set_linear_weight

INT8_SYMMETRIC_QMAX = 127

__all__ = [
    "INT8_SYMMETRIC_QMAX",
    "Int8PerTensorResult",
    "apply_fp16_weight_only",
    "apply_int8_pt_weight_only",
    "fake_quantize_fp16_tensor",
    "quantize_int8_per_tensor",
]


@dataclass(frozen=True)
class Int8PerTensorResult:
    """Outputs of symmetric INT8 per-tensor quantization."""

    w_hat: torch.Tensor
    q_int8: torch.Tensor
    w_clipped: torch.Tensor
    scale: float
    clip_val: float
    absmax: float
    clip_percentile: float | None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar quantization metadata."""
        return {
            "scale": self.scale,
            "clip_val": self.clip_val,
            "absmax": self.absmax,
            "clip_percentile": self.clip_percentile,
            "qmin": -INT8_SYMMETRIC_QMAX,
            "qmax": INT8_SYMMETRIC_QMAX,
        }


def quantize_int8_per_tensor(
    weight: torch.Tensor,
    *,
    clip_percentile: float | None = None,
    qmax: int = INT8_SYMMETRIC_QMAX,
) -> Int8PerTensorResult:
    """Apply symmetric INT8 per-tensor fake quantization to a tensor.

    Formula:
        clip_val = absmax                                   (if clip_percentile is None)
        clip_val = quantile(|weight|, clip_percentile/100)  (otherwise)
        w_clipped = clamp(weight, -clip_val, clip_val)
        scale     = clip_val / qmax
        q_int8    = clamp(round(w_clipped / scale), -qmax, qmax)
        w_hat     = q_int8 * scale

    Args:
        weight: Input FP32 (or floating-point) weight tensor.
        clip_percentile: Optional percentile in (0, 100] for clipping threshold
            (e.g., 99.9). When `None`, no clipping is performed (`INT8-PT`).
        qmax: Positive symmetric integer bound (defaults to 127 for range [-127, 127]).

    Returns:
        `Int8PerTensorResult` containing `w_hat`, `q_int8`, `w_clipped`, and scalars.
    """
    if weight.numel() == 0:
        raise ValueError("Cannot quantize an empty tensor.")
    if qmax <= 0 or qmax > 127:
        raise ValueError(f"qmax must be in [1, 127], got {qmax}.")
    if clip_percentile is not None and not (0.0 < clip_percentile <= 100.0):
        raise ValueError(
            f"clip_percentile must be in (0, 100], got {clip_percentile}."
        )

    w_f32 = weight.detach().to(torch.float32)
    abs_w = w_f32.abs()
    absmax = float(abs_w.max().item())

    if absmax == 0.0:
        zeros_f32 = torch.zeros_like(w_f32)
        zeros_i8 = torch.zeros(w_f32.shape, dtype=torch.int8, device=w_f32.device)
        return Int8PerTensorResult(
            w_hat=zeros_f32,
            q_int8=zeros_i8,
            w_clipped=zeros_f32.clone(),
            scale=0.0,
            clip_val=0.0,
            absmax=0.0,
            clip_percentile=clip_percentile,
        )

    if clip_percentile is None or clip_percentile == 100.0:
        clip_val = absmax
    else:
        q = float(clip_percentile) / 100.0
        clip_val = float(torch.quantile(abs_w.reshape(-1), q).item())
        if clip_val == 0.0:
            zeros_f32 = torch.zeros_like(w_f32)
            zeros_i8 = torch.zeros(w_f32.shape, dtype=torch.int8, device=w_f32.device)
            return Int8PerTensorResult(
                w_hat=zeros_f32,
                q_int8=zeros_i8,
                w_clipped=zeros_f32.clone(),
                scale=0.0,
                clip_val=0.0,
                absmax=absmax,
                clip_percentile=clip_percentile,
            )

    w_clipped = torch.clamp(w_f32, min=-clip_val, max=clip_val)
    scale = clip_val / float(qmax)

    q_float = torch.clamp(torch.round(w_clipped / scale), min=-qmax, max=qmax)
    q_int8 = q_float.to(torch.int8)
    w_hat = (q_int8.to(torch.float32) * scale).to(dtype=weight.dtype)

    return Int8PerTensorResult(
        w_hat=w_hat,
        q_int8=q_int8,
        w_clipped=w_clipped,
        scale=scale,
        clip_val=clip_val,
        absmax=absmax,
        clip_percentile=clip_percentile,
    )


def apply_int8_pt_weight_only(
    model: nn.Module,
    *,
    clip_percentile: float | None = None,
    layer_names: set[str] | None = None,
    qmax: int = INT8_SYMMETRIC_QMAX,
) -> tuple[nn.Module, dict[str, dict[str, Any]]]:
    """Apply symmetric INT8-PT (or INT8-PT-clip) to nn.Linear weights on a clone.

    Args:
        model: Source model (never mutated).
        clip_percentile: Optional percentile in (0, 100] for `INT8-PT-clip`.
        layer_names: Optional subset of `nn.Linear` module names to quantize.
            If `None`, all `nn.Linear` layers are quantized.
        qmax: Positive symmetric integer bound (defaults to 127).

    Returns:
        `(quantized_model, layer_metadata)` where `layer_metadata` maps each
        quantized layer name to its scalar quantization metadata.
    """
    quantized_model = clone_model(model)
    layer_metadata: dict[str, dict[str, Any]] = {}

    for name, module in quantized_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if layer_names is not None and name not in layer_names:
            continue

        weight = get_linear_weight(module)
        result = quantize_int8_per_tensor(
            weight,
            clip_percentile=clip_percentile,
            qmax=qmax,
        )
        set_linear_weight(module, result.w_hat)
        layer_metadata[name] = result.to_metadata_dict()

    return quantized_model, layer_metadata
