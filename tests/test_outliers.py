"""Unit tests for reproducible outlier injection and verification."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from a2q.outliers import (
    VALID_PATTERNS,
    inject_outliers,
    inject_outliers_into_tensor,
    verify_injection,
)


def _make_sample_weight(rows: int = 8, cols: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((rows, cols), generator=generator, dtype=torch.float32) * 0.1


def test_inject_outliers_reproducible_same_seed() -> None:
    """Same seed, pattern, and kappa must yield identical weights and log entries."""
    weight = _make_sample_weight()

    for pattern in VALID_PATTERNS:
        contam_1, log_1 = inject_outliers_into_tensor(
            weight,
            pattern=pattern,
            kappa=10.0,
            seed=123,
            num_outliers=4,
            layer_name="layer.0",
        )
        contam_2, log_2 = inject_outliers_into_tensor(
            weight,
            pattern=pattern,
            kappa=10.0,
            seed=123,
            num_outliers=4,
            layer_name="layer.0",
        )

        assert torch.equal(contam_1, contam_2)
        assert log_1.coordinates == log_2.coordinates
        assert log_1.injected_values == log_2.injected_values
        assert log_1.verified is True
        assert log_2.verified is True


def test_inject_outliers_spatial_patterns() -> None:
    """Verify coordinate geometry for single, row_concentrated, spread_rows, same_column."""
    weight = _make_sample_weight(rows=10, cols=10)

    # single -> 1 coordinate
    _, log_single = inject_outliers_into_tensor(
        weight, pattern="single", kappa=5.0, seed=42, num_outliers=4
    )
    assert len(log_single.coordinates) == 1

    # row_concentrated -> all coordinates share the exact same row
    _, log_row = inject_outliers_into_tensor(
        weight, pattern="row_concentrated", kappa=5.0, seed=42, num_outliers=4
    )
    rows_row = {r for r, _ in log_row.coordinates}
    assert len(log_row.coordinates) == 4
    assert len(rows_row) == 1

    # spread_rows -> all coordinates lie on distinct rows
    _, log_spread = inject_outliers_into_tensor(
        weight, pattern="spread_rows", kappa=5.0, seed=42, num_outliers=4
    )
    rows_spread = {r for r, _ in log_spread.coordinates}
    assert len(log_spread.coordinates) == 4
    assert len(rows_spread) == 4

    # same_column -> all coordinates share the exact same column
    _, log_col = inject_outliers_into_tensor(
        weight, pattern="same_column", kappa=5.0, seed=42, num_outliers=4
    )
    cols_col = {c for _, c in log_col.coordinates}
    assert len(log_col.coordinates) == 4
    assert len(cols_col) == 1


def test_inject_outliers_preserves_sign_and_does_not_mutate_source() -> None:
    """Injection must clone the tensor, preserve sign, and scale by kappa * absmax."""
    weight = _make_sample_weight()
    weight_orig = weight.clone()
    orig_absmax = float(weight.abs().max().item())

    contam, log_entry = inject_outliers_into_tensor(
        weight,
        pattern="spread_rows",
        kappa=25.0,
        seed=7,
        num_outliers=3,
    )

    # Source tensor untouched
    assert torch.equal(weight, weight_orig)
    assert log_entry.original_absmax == pytest.approx(orig_absmax)
    assert log_entry.target_magnitude == pytest.approx(25.0 * orig_absmax)
    assert log_entry.injected_absmax == pytest.approx(25.0 * orig_absmax)

    for (r, c), orig_val, new_val in zip(
        log_entry.coordinates,
        log_entry.original_values,
        log_entry.injected_values,
        strict=True,
    ):
        expected_sign = -1.0 if orig_val < 0.0 else 1.0
        assert float(contam[r, c].item()) == pytest.approx(expected_sign * 25.0 * orig_absmax)
        assert new_val == pytest.approx(expected_sign * 25.0 * orig_absmax)

    as_dict = log_entry.to_dict()
    assert as_dict["num_injected"] == 3
    assert as_dict["verified"] is True


def test_verify_injection_detects_unexpected_modification() -> None:
    """verify_injection must return False if an unrequested entry is modified."""
    clean = _make_sample_weight(rows=4, cols=4)
    contam = clean.clone()
    contam[0, 1] = 99.0
    contam[2, 3] = -99.0

    assert verify_injection(clean, contam, [(0, 1), (2, 3)]) is True
    assert verify_injection(clean, contam, [(0, 1)]) is False


def test_inject_outliers_model_level_non_destructive() -> None:
    """inject_outliers must clone the model and modify only the target nn.Linear layer."""

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(6, 5)
            self.fc2 = nn.Linear(5, 2)

    model = TinyModel()
    fc1_orig = model.fc1.weight.detach().clone()
    fc2_orig = model.fc2.weight.detach().clone()

    contam_model, log_entry = inject_outliers(
        model,
        layer_name="fc1",
        pattern="row_concentrated",
        kappa=10.0,
        seed=42,
        num_outliers=2,
    )

    assert torch.equal(model.fc1.weight, fc1_orig)
    assert torch.equal(model.fc2.weight, fc2_orig)
    assert torch.equal(contam_model.fc2.weight, fc2_orig)
    assert not torch.equal(contam_model.fc1.weight, fc1_orig)
    assert log_entry.layer_name == "fc1"


def test_inject_outliers_validation_errors() -> None:
    """Invalid shapes, patterns, kappas, or missing layers must raise errors."""
    w = _make_sample_weight(rows=4, cols=4)

    with pytest.raises(ValueError, match="2D weight tensor"):
        inject_outliers_into_tensor(torch.ones(4), pattern="single", kappa=2.0)
    with pytest.raises(ValueError, match="VALID_KAPPAS"):
        inject_outliers_into_tensor(w, pattern="single", kappa=3.0)
    with pytest.raises(ValueError, match="all-zero"):
        inject_outliers_into_tensor(torch.zeros((4, 4)), pattern="single", kappa=2.0)
    with pytest.raises(ValueError, match="single row"):
        inject_outliers_into_tensor(w, pattern="row_concentrated", kappa=2.0, num_outliers=5)
    with pytest.raises(ValueError, match="distinct rows"):
        inject_outliers_into_tensor(w, pattern="spread_rows", kappa=2.0, num_outliers=5)

    model = nn.Sequential(nn.Linear(4, 2))
    with pytest.raises(KeyError, match="not found"):
        inject_outliers(model, layer_name="missing", pattern="single", kappa=2.0)
