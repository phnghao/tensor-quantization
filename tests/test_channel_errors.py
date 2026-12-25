
"""Unit tests for quantization error diagnostics."""

import pytest
import torch

from a2q.channel_errors import (
    compare_pt_pc_channel_errors,
    compute_per_channel_mse,
    compute_single_layer_output_error,
    summarize_channel_errors,
)


def test_compute_per_channel_mse():
    reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    reconstructed = torch.tensor([[2.0, 2.0], [3.0, 2.0]])

    for dim in (0, 1):
        result = compute_per_channel_mse(
            reference, reconstructed, dim=dim
        )
        assert [row["mse"] for row in result] == [0.5, 2.0]


def test_compute_per_channel_mse_validation():
    weight = torch.ones(2, 3)

    with pytest.raises(ValueError):
        compute_per_channel_mse(weight, torch.ones(2, 4))

    with pytest.raises(ValueError):
        compute_per_channel_mse(weight, weight, dim=2)


def test_compare_pt_pc_channel_errors():
    weight = torch.randn(4, 5)
    original = weight.clone()

    result = compare_pt_pc_channel_errors(weight)

    assert len(result) == 4
    assert all(row["mse_pt"] >= 0 for row in result)
    assert all(row["mse_pc"] >= 0 for row in result)
    torch.testing.assert_close(weight, original)


def test_compare_pt_pc_zero_tensor():
    result = compare_pt_pc_channel_errors(torch.zeros(3, 4))

    assert all(row["mse_pt"] == 0 for row in result)
    assert all(row["mse_pc"] == 0 for row in result)
    assert all(row["mse_ratio_pt_over_pc"] is None for row in result)


def test_summarize_channel_errors():
    rows = [
        {"channel": 0, "mse_pt": 4.0, "mse_pc": 1.0},
        {"channel": 1, "mse_pt": 2.0, "mse_pc": 3.0},
        {"channel": 2, "mse_pt": 6.0, "mse_pc": 2.0},
    ]

    result = summarize_channel_errors(rows)

    assert result["mean_mse_pt"] == pytest.approx(4.0)
    assert result["mean_mse_pc"] == pytest.approx(2.0)
    assert result["channels_pc_better"] == 2
    assert result["num_channels"] == 3

    with pytest.raises(ValueError):
        summarize_channel_errors([])


@pytest.mark.parametrize("method", ["pt", "pc"])
def test_compute_single_layer_output_error(method):
    torch.manual_seed(42)
    inputs = torch.randn(2, 3, 4)
    weight = torch.randn(5, 4)

    result = compute_single_layer_output_error(
        inputs, weight, method=method
    )

    assert set(result) == {
        "output_mse",
        "output_mae",
        "output_max_ae",
        "output_relative_l2",
    }
    assert all(value >= 0 for value in result.values())


def test_compute_single_layer_output_error_zero_weights():
    inputs = torch.randn(2, 3, 4)
    weight = torch.zeros(5, 4)
    bias = torch.zeros(5)

    for method in ("pt", "pc"):
        result = compute_single_layer_output_error(
            inputs, weight, bias=bias, method=method
        )
        assert all(value == 0 for value in result.values())


def test_compute_single_layer_output_error_validation():
    inputs = torch.randn(2, 4)
    weight = torch.randn(3, 4)

    with pytest.raises(ValueError):
        compute_single_layer_output_error(
            inputs, weight, method="invalid"
        )

    with pytest.raises(ValueError):
        compute_single_layer_output_error(
            torch.randn(2, 5), weight
        )

    with pytest.raises(ValueError):
        compute_single_layer_output_error(
            inputs, torch.randn(2, 3, 4)
        )
