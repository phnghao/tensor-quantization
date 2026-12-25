"""Channel-wise error diagnostics for quantized weight matrices."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from a2q.int8_pc import quantize_int8_per_channel


def compute_per_channel_mse(
    reference: torch.Tensor, reconstructed: torch.Tensor, *, dim: int = 0
) -> list[dict[str, Any]]:
    """Return MSE for each channel; dim=0 groups output rows."""
    if reference.shape != reconstructed.shape or reference.ndim != 2:
        raise ValueError("reference and reconstructed must be same-shape 2D tensors")
    if dim not in (0, 1):
        raise ValueError("dim must be 0 or 1")
    reduce_dim = 1 if dim == 0 else 0
    mse = (
        reference.to(torch.float64) - reconstructed.to(torch.float64)
    ).square().mean(dim=reduce_dim)
    return [{"channel": i, "mse": float(v)} for i, v in enumerate(mse.cpu().tolist())]


def compare_pt_pc_channel_errors(
    weight: torch.Tensor, *, qmax: int = 127
) -> list[dict[str, Any]]:
    """Compare per-output-channel MSE for INT8-PT and INT8-PC(dim=0)."""
    # Same symmetric per-tensor formula as quantize_int8_per_tensor in quant.py.
    w = weight.detach().to(torch.float32)
    absmax = w.abs().max()
    if float(absmax) == 0.0:
        pt_hat = torch.zeros_like(w)
    else:
        scale = absmax / float(qmax)
        pt_hat = torch.round(w / scale).clamp(-qmax, qmax) * scale
    pc = quantize_int8_per_channel(weight, dim=0, qmax=qmax)
    pt_rows = compute_per_channel_mse(weight, pt_hat, dim=0)
    pc_rows = compute_per_channel_mse(weight, pc.w_hat, dim=0)
    return [
        {
            "channel": p["channel"],
            "mse_pt": p["mse"],
            "mse_pc": c["mse"],
            "mse_ratio_pt_over_pc": (
                p["mse"] / c["mse"] if c["mse"] > 0 else None
            ),
        }
        for p, c in zip(pt_rows, pc_rows, strict=True)
    ]


def summarize_channel_errors(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("rows must not be empty")
    pt = torch.tensor([r["mse_pt"] for r in rows], dtype=torch.float64)
    pc = torch.tensor([r["mse_pc"] for r in rows], dtype=torch.float64)
    return {
        "mean_mse_pt": float(pt.mean()),
        "mean_mse_pc": float(pc.mean()),
        "median_mse_pt": float(pt.median()),
        "median_mse_pc": float(pc.median()),
        "channels_pc_better": int((pc < pt).sum().item()),
        "num_channels": len(rows),
    }


def compute_single_layer_output_error(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    method: str = "pc",
) -> dict[str, float]:
    """Measure output error of one Linear layer under PT or PC weight quantization.

    ``inputs`` may have any leading batch/sequence dimensions; its last dimension
    must match ``weight.shape[1]``. This isolates weight quantization error from
    downstream layers and model-level effects.
    """
    if weight.ndim != 2 or inputs.shape[-1] != weight.shape[1]:
        raise ValueError("inputs last dimension must match a 2D Linear weight")
    if method not in {"pt", "pc"}:
        raise ValueError("method must be 'pt' or 'pc'")
    if method == "pc":
        reconstructed = quantize_int8_per_channel(weight, dim=0).w_hat
    else:
        w = weight.detach().to(torch.float32)
        absmax = w.abs().max()
        if float(absmax) == 0.0:
            reconstructed = torch.zeros_like(w)
        else:
            scale = absmax / 127.0
            reconstructed = (
                torch.round(w / scale).clamp(-127, 127) * scale
            ).to(weight.dtype)
    ref = F.linear(inputs, weight, bias)
    quantized = F.linear(inputs, reconstructed, bias)
    difference = quantized.to(torch.float64) - ref.to(torch.float64)
    ref_norm = torch.linalg.vector_norm(ref.to(torch.float64))
    error_norm = torch.linalg.vector_norm(difference)
    return {
        "output_mse": float(difference.square().mean()),
        "output_mae": float(difference.abs().mean()),
        "output_max_ae": float(difference.abs().max()),
        "output_relative_l2": (
            float(error_norm / ref_norm) if float(ref_norm) > 0.0 else 0.0
        ),
    }
