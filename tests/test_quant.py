"""Unit tests for symmetric INT8-PT, INT8-PT-clip, and unified FP16 re-exports."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from a2q.quant import (
    INT8_SYMMETRIC_QMAX,
    apply_fp16_weight_only,
    apply_int8_pt_weight_only,
    fake_quantize_fp16_tensor,
    quantize_int8_per_tensor,
)


def test_quantize_int8_per_tensor_unclipped_error_bound() -> None:
    """For unclipped symmetric INT8-PT, max absolute error must be <= step / 2."""
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn((32, 64), generator=generator, dtype=torch.float32) * 0.2

    res = quantize_int8_per_tensor(weight, clip_percentile=None)

    expected_absmax = float(weight.abs().max().item())
    expected_scale = expected_absmax / INT8_SYMMETRIC_QMAX
    max_ae = float((res.w_hat - weight).abs().max().item())

    assert res.absmax == pytest.approx(expected_absmax)
    assert res.clip_val == pytest.approx(expected_absmax)
    assert res.scale == pytest.approx(expected_scale)
    assert res.clip_percentile is None
    assert res.q_int8.dtype == torch.int8
    assert int(res.q_int8.min().item()) >= -INT8_SYMMETRIC_QMAX
    assert int(res.q_int8.max().item()) <= INT8_SYMMETRIC_QMAX
    # Rounding error bound: |w_hat - w| <= scale / 2 (with tiny float32 tolerance)
    assert max_ae <= (res.scale / 2.0) + 1e-7
    assert torch.allclose(res.w_clipped, weight)


def test_quantize_int8_per_tensor_hand_calculated() -> None:
    """Verify exact scale, q_int8, and w_hat on a simple hand-crafted tensor."""
    weight = torch.tensor([-127.0, -1.2, 0.0, 1.6, 127.0], dtype=torch.float32)

    res = quantize_int8_per_tensor(weight)

    assert res.scale == pytest.approx(1.0)
    assert torch.equal(res.q_int8, torch.tensor([-127, -1, 0, 2, 127], dtype=torch.int8))
    assert torch.allclose(
        res.w_hat,
        torch.tensor([-127.0, -1.0, 0.0, 2.0, 127.0], dtype=torch.float32),
    )


def test_quantize_int8_per_tensor_clipping_reduces_scale() -> None:
    """INT8-PT-clip should ignore extreme outliers when computing scale."""
    weight = torch.linspace(-1.0, 1.0, steps=100, dtype=torch.float32)
    weight[0] = 50.0  # Extreme outlier

    res_pt = quantize_int8_per_tensor(weight, clip_percentile=None)
    res_clip = quantize_int8_per_tensor(weight, clip_percentile=99.0)

    assert res_clip.clip_val < res_pt.clip_val
    assert res_clip.scale < res_pt.scale
    assert res_clip.clip_percentile == pytest.approx(99.0)
    # Outlier entry is clipped to clip_val before rounding
    assert float(res_clip.w_clipped[0].item()) == pytest.approx(res_clip.clip_val)
    assert int(res_clip.q_int8[0].item()) == INT8_SYMMETRIC_QMAX


def test_quantize_int8_per_tensor_zero_tensor() -> None:
    """All-zero tensor must produce zero outputs and scale 0.0 without NaN."""
    weight = torch.zeros((4, 4), dtype=torch.float32)
    res = quantize_int8_per_tensor(weight)

    assert res.scale == 0.0
    assert res.absmax == 0.0
    assert res.clip_val == 0.0
    assert torch.equal(res.q_int8, torch.zeros((4, 4), dtype=torch.int8))
    assert torch.equal(res.w_hat, weight)


def test_quantize_int8_per_tensor_validation_errors() -> None:
    """Invalid inputs must raise ValueError."""
    with pytest.raises(ValueError, match="empty tensor"):
        quantize_int8_per_tensor(torch.empty(0))
    with pytest.raises(ValueError, match="qmax"):
        quantize_int8_per_tensor(torch.ones(2, 2), qmax=0)
    with pytest.raises(ValueError, match="qmax"):
        quantize_int8_per_tensor(torch.ones(2, 2), qmax=128)
    with pytest.raises(ValueError, match="clip_percentile"):
        quantize_int8_per_tensor(torch.ones(2, 2), clip_percentile=0.0)
    with pytest.raises(ValueError, match="clip_percentile"):
        quantize_int8_per_tensor(torch.ones(2, 2), clip_percentile=101.0)


def test_apply_int8_pt_weight_only_does_not_mutate_source() -> None:
    """apply_int8_pt_weight_only must clone the model and respect layer_names."""

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 3)
            self.fc2 = nn.Linear(3, 2)

    model = TinyModel()
    fc1_orig = model.fc1.weight.detach().clone()
    fc2_orig = model.fc2.weight.detach().clone()

    q_model, meta = apply_int8_pt_weight_only(model, layer_names={"fc1"})

    # Source model weights are untouched
    assert torch.equal(model.fc1.weight, fc1_orig)
    assert torch.equal(model.fc2.weight, fc2_orig)

    # Only fc1 was quantized
    assert set(meta.keys()) == {"fc1"}
    assert torch.equal(q_model.fc2.weight, fc2_orig)
    assert meta["fc1"]["qmax"] == INT8_SYMMETRIC_QMAX


def test_fp16_helpers_reexported_from_quant() -> None:
    """Unified quant module must re-export FP16 helpers cleanly."""
    assert callable(fake_quantize_fp16_tensor)
    assert callable(apply_fp16_weight_only)
