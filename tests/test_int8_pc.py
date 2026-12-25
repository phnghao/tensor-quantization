"""Unit tests for INT8 per-channel quantization."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from a2q.int8_pc import (
    apply_int8_pc_axis1_weight_only,
    apply_int8_pc_weight_only,
    quantize_int8_per_channel,
)


def test_pc_dim0_has_one_scale_per_output_row() -> None:
    w = torch.tensor([[1.0, -2.0], [100.0, 50.0]])
    result = quantize_int8_per_channel(w, dim=0)
    assert result.scales.shape == (2,)
    assert result.dim == 0
    assert torch.allclose(result.w_hat[0], w[0], atol=result.scales[0] / 2 + 1e-6)


def test_pc_dim1_is_column_control() -> None:
    w = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    result = quantize_int8_per_channel(w, dim=1)
    assert result.scales.shape == (4,)
    assert result.dim == 1


def test_pc_zero_channel_and_validation() -> None:
    w = torch.tensor([[0.0, 0.0], [1.0, -1.0]])
    result = quantize_int8_per_channel(w)
    assert torch.equal(result.w_hat[0], torch.zeros(2))
    with pytest.raises(ValueError):
        quantize_int8_per_channel(torch.ones(2, 2), dim=2)
    with pytest.raises(ValueError):
        quantize_int8_per_channel(torch.ones(2, 2, 2))


def test_apply_pc_does_not_mutate_source_and_axis1_wrapper() -> None:
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    original = model[0].weight.detach().clone()
    q_model, meta = apply_int8_pc_weight_only(model, layer_names={"0"})
    assert torch.equal(model[0].weight, original)
    assert set(meta) == {"0"}
    assert meta["0"]["dim"] == 0
    _, axis_meta = apply_int8_pc_axis1_weight_only(model, layer_names={"0"})
    assert axis_meta["0"]["dim"] == 1
    assert not torch.equal(q_model[0].weight, original)
