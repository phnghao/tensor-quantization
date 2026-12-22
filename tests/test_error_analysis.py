"""Unit tests for tensor error metrics and clip/round error decomposition."""

from __future__ import annotations

import math

import pytest
import torch

from a2q.error_analysis import compute_tensor_error_metrics, decompose_clip_round_error


def test_compute_tensor_error_metrics_hand_calculated() -> None:
    """Verify MaxAE, MAE, MSE, Relative Frobenius, step_size, and dead zone by hand."""
    # w_ref = [0.0, 2.0, -4.0, 2.0]
    # w_hat = [0.0, 1.0, -2.0, 2.0]
    # diff  = [0.0, -1.0, 2.0, 0.0]
    w_ref = torch.tensor([0.0, 2.0, -4.0, 2.0], dtype=torch.float32)
    w_hat = torch.tensor([0.0, 1.0, -2.0, 2.0], dtype=torch.float32)

    metrics = compute_tensor_error_metrics(w_ref, w_hat, step_size=0.5)

    assert metrics.max_ae == pytest.approx(2.0)
    assert metrics.mae == pytest.approx(0.75)  # (0 + 1 + 2 + 0) / 4
    assert metrics.mse == pytest.approx(1.25)  # (0 + 1 + 4 + 0) / 4
    # ||diff||_2 = sqrt(5), ||w_ref||_2 = sqrt(0 + 4 + 16 + 4) = sqrt(24)
    assert metrics.relative_frobenius == pytest.approx(math.sqrt(5.0 / 24.0))
    assert metrics.step_size == pytest.approx(0.5)
    # Only element index 0 is zero in w_hat -> 1 / 4 = 0.25
    assert metrics.dead_zone_fraction == pytest.approx(0.25)

    as_dict = metrics.to_dict()
    assert set(as_dict.keys()) == {
        "max_ae",
        "mae",
        "mse",
        "relative_frobenius",
        "step_size",
        "dead_zone_fraction",
    }


def test_compute_tensor_error_metrics_zero_reference_and_dead_zone_atol() -> None:
    """Zero reference should avoid NaN and respect dead_zone_atol."""
    w_ref = torch.zeros((2, 2), dtype=torch.float32)
    w_hat = torch.tensor([[0.0, 1e-4], [-1e-4, 0.5]], dtype=torch.float32)

    metrics = compute_tensor_error_metrics(w_ref, w_hat, dead_zone_atol=1e-3)

    assert metrics.relative_frobenius == 0.0
    assert not math.isnan(metrics.relative_frobenius)
    assert metrics.step_size is None
    # 3 of 4 entries satisfy |w_hat| <= 1e-3
    assert metrics.dead_zone_fraction == pytest.approx(0.75)


def test_compute_tensor_error_metrics_validation_errors() -> None:
    """Mismatched shapes and empty tensors must raise ValueError."""
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_tensor_error_metrics(torch.ones(2, 2), torch.ones(4))

    with pytest.raises(ValueError, match="empty tensor"):
        compute_tensor_error_metrics(torch.empty(0), torch.empty(0))


def test_decompose_clip_round_error_hand_calculated() -> None:
    """Verify exact e_total = e_clip + e_round identity with hand-calculated values."""
    # Example with clipping threshold c = 2.0 and rounding to nearest integer
    w_ref = torch.tensor([0.2, 1.6, 3.5, -2.8], dtype=torch.float32)
    w_clipped = torch.tensor([0.2, 1.6, 2.0, -2.0], dtype=torch.float32)
    w_hat = torch.tensor([0.0, 2.0, 2.0, -2.0], dtype=torch.float32)

    decomp = decompose_clip_round_error(w_ref, w_clipped, w_hat)

    expected_clip = torch.tensor([0.0, 0.0, -1.5, 0.8], dtype=torch.float64)
    expected_round = torch.tensor([-0.2, 0.4, 0.0, 0.0], dtype=torch.float64)
    expected_total = torch.tensor([-0.2, 0.4, -1.5, 0.8], dtype=torch.float64)

    assert torch.allclose(decomp.e_clip, expected_clip, atol=1e-7)
    assert torch.allclose(decomp.e_round, expected_round, atol=1e-7)
    assert torch.allclose(decomp.e_total, expected_total, atol=1e-7)
    assert torch.allclose(decomp.e_total, decomp.e_clip + decomp.e_round, atol=1e-12)

    # clip MSE: (0 + 0 + 2.25 + 0.64) / 4 = 0.7225
    assert decomp.clip_mse == pytest.approx(0.7225)
    # round MSE: (0.04 + 0.16 + 0 + 0) / 4 = 0.05
    assert decomp.round_mse == pytest.approx(0.05)
    # total MSE: (0.04 + 0.16 + 2.25 + 0.64) / 4 = 0.7725
    assert decomp.total_mse == pytest.approx(0.7725)
    assert decomp.identity_max_abs_diff == pytest.approx(0.0, abs=1e-12)

    summary = decomp.summary_dict()
    assert "total_mse" in summary and "e_total" not in summary


def test_decompose_clip_round_error_unclipped() -> None:
    """When w_clipped == w_ref, clipping error must be identically zero."""
    w_ref = torch.tensor([-0.7, 0.3, 1.2], dtype=torch.float32)
    w_hat = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)

    decomp = decompose_clip_round_error(w_ref, w_ref, w_hat)

    assert decomp.clip_mse == 0.0
    assert decomp.clip_l2 == 0.0
    assert torch.allclose(decomp.e_total, decomp.e_round, atol=1e-12)


def test_decompose_clip_round_error_shape_mismatch() -> None:
    """Shape mismatch between any pair of tensors must raise ValueError."""
    w = torch.ones(2, 3)
    with pytest.raises(ValueError, match="Shape mismatch"):
        decompose_clip_round_error(w, torch.ones(3, 2), w)
    with pytest.raises(ValueError, match="Shape mismatch"):
        decompose_clip_round_error(w, w, torch.ones(6))
