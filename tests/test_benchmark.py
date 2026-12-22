"""Unit tests for real disk-size measurement and CPU latency benchmarking."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from torch import nn

from a2q.benchmark import measure_cpu_latency, measure_serialized_size_bytes


def test_measure_serialized_size_bytes_writes_and_measures(tmp_path: Path) -> None:
    """Verify actual saved file sizes match os.path.getsize and separate metadata."""
    state = {
        "fc1.weight": torch.randint(-127, 128, (16, 16), dtype=torch.int8),
        "fc2.weight": torch.randint(-127, 128, (8, 16), dtype=torch.int8),
    }
    metadata = {
        "fc1.weight": {"scale": 0.01, "clip_val": 1.27},
        "fc2.weight": {"scale": 0.02, "clip_val": 2.54},
    }

    res = measure_serialized_size_bytes(
        state,
        metadata,
        output_dir=tmp_path,
        prefix="int8_pt",
    )

    assert Path(res.weight_file).exists()
    assert Path(res.metadata_file).exists()
    assert res.weight_bytes == os.path.getsize(res.weight_file)
    assert res.metadata_bytes == os.path.getsize(res.metadata_file)
    assert res.total_bytes == res.weight_bytes + res.metadata_bytes
    assert res.weight_bytes > 0
    assert res.metadata_bytes > 0

    as_dict = res.to_dict()
    assert set(as_dict.keys()) == {
        "weight_bytes",
        "metadata_bytes",
        "total_bytes",
        "weight_file",
        "metadata_file",
    }


def test_measure_serialized_size_bytes_tempdir_and_validation() -> None:
    """Default output_dir uses a temporary directory; empty state raises ValueError."""
    state = {"w": torch.zeros((4, 4), dtype=torch.int8)}
    res = measure_serialized_size_bytes(state, {"w": {"scale": 0.0}})

    assert res.total_bytes == res.weight_bytes + res.metadata_bytes
    assert not Path(res.weight_file).exists()  # Temp dir cleaned up

    with pytest.raises(ValueError, match="must not be empty"):
        measure_serialized_size_bytes({}, {})


def test_measure_cpu_latency_returns_valid_stats() -> None:
    """Verify warm-up, repeated runs, ignore_keys filtering, and Median/IQR."""

    class DictInputModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model = DictInputModel()
    batches = [
        {"x": torch.randn(4, 8), "labels": torch.tensor([0, 1, 0, 1]), "idx": torch.arange(4)}
        for _ in range(3)
    ]

    res = measure_cpu_latency(
        model,
        batches,
        warmup_runs=1,
        benchmark_runs=4,
    )

    assert res.warmup_runs == 1
    assert res.benchmark_runs == 4
    assert len(res.runs_s) == 4
    assert all(t > 0.0 for t in res.runs_s)
    assert res.min_s <= res.q25_s <= res.median_s <= res.q75_s <= res.max_s
    assert res.iqr_s == pytest.approx(res.q75_s - res.q25_s)

    as_dict = res.to_dict()
    assert "median_s" in as_dict and "iqr_s" in as_dict


def test_measure_cpu_latency_validation_errors() -> None:
    """Invalid warmup_runs or benchmark_runs must raise ValueError."""
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="warmup_runs"):
        measure_cpu_latency(model, [], warmup_runs=-1, benchmark_runs=1)
    with pytest.raises(ValueError, match="benchmark_runs"):
        measure_cpu_latency(model, [], warmup_runs=0, benchmark_runs=0)
