"""Error metrics and exact clipping/rounding decomposition for quantization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class TensorErrorMetrics:
    """Summary error metrics comparing a quantized tensor to its reference."""

    max_ae: float
    mae: float
    mse: float
    relative_frobenius: float
    step_size: float | None
    dead_zone_fraction: float

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ErrorDecomposition:
    """Exact decomposition of quantization error: e_total = e_clip + e_round."""

    e_total: torch.Tensor
    e_clip: torch.Tensor
    e_round: torch.Tensor
    total_mse: float
    clip_mse: float
    round_mse: float
    total_l2: float
    clip_l2: float
    round_l2: float
    identity_max_abs_diff: float

    def summary_dict(self) -> dict[str, float]:
        """Return scalar summary statistics (excluding raw error tensors)."""
        return {
            "total_mse": self.total_mse,
            "clip_mse": self.clip_mse,
            "round_mse": self.round_mse,
            "total_l2": self.total_l2,
            "clip_l2": self.clip_l2,
            "round_l2": self.round_l2,
            "identity_max_abs_diff": self.identity_max_abs_diff,
        }


def _validate_same_shape(
    reference: torch.Tensor,
    other: torch.Tensor,
    *,
    other_name: str = "other",
) -> None:
    """Validate that two tensors are non-empty and share the exact same shape."""
    if reference.shape != other.shape:
        raise ValueError(
            f"Shape mismatch: reference has shape {tuple(reference.shape)}, "
            f"but {other_name} has shape {tuple(other.shape)}."
        )
    if reference.numel() == 0:
        raise ValueError("Cannot compute error metrics on an empty tensor.")


def compute_tensor_error_metrics(
    w_ref: torch.Tensor,
    w_hat: torch.Tensor,
    *,
    step_size: float | None = None,
    dead_zone_atol: float = 0.0,
) -> TensorErrorMetrics:
    """Compute global error metrics between reference and quantized tensors.

    All reductions are performed in float64 to avoid precision loss on small
    weight values.

    Args:
        w_ref: Original reference tensor (e.g., FP32 weights).
        w_hat: Reconstructed/fake-quantized tensor of the same shape.
        step_size: Quantization step size (scale `s` for uniform INT8), if applicable.
        dead_zone_atol: Absolute threshold below which a quantized value is counted
            as zero (dead zone). Defaults to `0.0` (exact zero).

    Returns:
        `TensorErrorMetrics` containing MaxAE, MAE, MSE, Relative Frobenius error,
        step size, and dead-zone fraction.
    """
    _validate_same_shape(w_ref, w_hat, other_name="w_hat")

    ref_f64 = w_ref.detach().to(torch.float64)
    hat_f64 = w_hat.detach().to(torch.float64)
    diff = hat_f64 - ref_f64
    abs_diff = diff.abs()

    max_ae = float(abs_diff.max().item())
    mae = float(abs_diff.mean().item())
    mse = float(diff.square().mean().item())

    ref_norm = float(torch.linalg.vector_norm(ref_f64).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    relative_frobenius = diff_norm / ref_norm if ref_norm > 0.0 else 0.0

    dead_zone_fraction = float((hat_f64.abs() <= dead_zone_atol).to(torch.float64).mean().item())

    return TensorErrorMetrics(
        max_ae=max_ae,
        mae=mae,
        mse=mse,
        relative_frobenius=relative_frobenius,
        step_size=float(step_size) if step_size is not None else None,
        dead_zone_fraction=dead_zone_fraction,
    )


def decompose_clip_round_error(
    w_ref: torch.Tensor,
    w_clipped: torch.Tensor,
    w_hat: torch.Tensor,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-10,
) -> ErrorDecomposition:
    """Decompose total quantization error into clipping and rounding components.

    Using the standard telescoping identity in float64:
        e_clip  = w_clipped - w_ref
        e_round = w_hat - w_clipped
        e_total = w_hat - w_ref = e_clip + e_round

    Args:
        w_ref: Original unclipped reference tensor.
        w_clipped: Tensor after clipping (before rounding/quantization).
            For unclipped quantization, pass `w_ref`.
        w_hat: Final reconstructed/fake-quantized tensor.
        atol: Absolute tolerance for verifying `e_total == e_clip + e_round`.
        rtol: Relative tolerance for verifying `e_total == e_clip + e_round`.

    Returns:
        `ErrorDecomposition` with exact float64 error tensors and scalar norms/MSEs.
    """
    _validate_same_shape(w_ref, w_clipped, other_name="w_clipped")
    _validate_same_shape(w_ref, w_hat, other_name="w_hat")

    ref_f64 = w_ref.detach().to(torch.float64)
    clip_f64 = w_clipped.detach().to(torch.float64)
    hat_f64 = w_hat.detach().to(torch.float64)

    e_clip = clip_f64 - ref_f64
    e_round = hat_f64 - clip_f64
    e_total = hat_f64 - ref_f64

    identity_max_abs_diff = float((e_total - (e_clip + e_round)).abs().max().item())
    if not torch.allclose(e_total, e_clip + e_round, atol=atol, rtol=rtol):
        raise ValueError(
            "Error decomposition identity failed: "
            f"max|e_total - (e_clip + e_round)| = {identity_max_abs_diff:.3e}"
        )

    return ErrorDecomposition(
        e_total=e_total,
        e_clip=e_clip,
        e_round=e_round,
        total_mse=float(e_total.square().mean().item()),
        clip_mse=float(e_clip.square().mean().item()),
        round_mse=float(e_round.square().mean().item()),
        total_l2=float(torch.linalg.vector_norm(e_total).item()),
        clip_l2=float(torch.linalg.vector_norm(e_clip).item()),
        round_l2=float(torch.linalg.vector_norm(e_round).item()),
        identity_max_abs_diff=identity_max_abs_diff,
    )
