"""Real disk-size measurement and CPU inference latency benchmarking."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class StorageBenchmarkResult:
    """Actual on-disk storage footprint measured via os.path.getsize."""

    weight_bytes: int
    metadata_bytes: int
    total_bytes: int
    weight_file: str
    metadata_file: str

    def to_dict(self) -> dict[str, Any]:
        """Convert storage metrics to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LatencyBenchmarkResult:
    """Summary CPU inference latency statistics across repeated benchmark runs."""

    median_s: float
    iqr_s: float
    q25_s: float
    q75_s: float
    mean_s: float
    min_s: float
    max_s: float
    warmup_runs: int
    benchmark_runs: int
    runs_s: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Convert latency statistics to a JSON-serializable dictionary."""
        return asdict(self)


def measure_serialized_size_bytes(
    quantized_state: Mapping[str, torch.Tensor],
    scales_metadata: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    prefix: str = "artifact",
) -> StorageBenchmarkResult:
    """Measure real disk size of quantized weights and scale metadata separately.

    Uses `os.path.getsize` on files actually written to disk rather than
    theoretical bit-count estimates.

    Args:
        quantized_state: Mapping of parameter/layer names to quantized tensors.
        scales_metadata: JSON-serializable mapping of scale/clipping metadata.
        output_dir: Optional directory to write files into. If `None`, a temporary
            directory is used and cleaned up automatically after measurement.
        prefix: Filename prefix for the serialized artifacts.

    Returns:
        `StorageBenchmarkResult` with `weight_bytes`, `metadata_bytes`, and `total_bytes`.
    """
    if not quantized_state:
        raise ValueError("quantized_state must not be empty.")

    def _write_and_measure(target_dir: Path) -> StorageBenchmarkResult:
        target_dir.mkdir(parents=True, exist_ok=True)
        weight_path = target_dir / f"{prefix}_weights.pt"
        metadata_path = target_dir / f"{prefix}_scales.json"

        cpu_state = {name: tensor.detach().cpu() for name, tensor in quantized_state.items()}
        torch.save(cpu_state, weight_path)

        metadata_path.write_text(
            json.dumps(scales_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        weight_bytes = int(os.path.getsize(weight_path))
        metadata_bytes = int(os.path.getsize(metadata_path))
        return StorageBenchmarkResult(
            weight_bytes=weight_bytes,
            metadata_bytes=metadata_bytes,
            total_bytes=weight_bytes + metadata_bytes,
            weight_file=str(weight_path),
            metadata_file=str(metadata_path),
        )

    if output_dir is not None:
        return _write_and_measure(Path(output_dir))

    with tempfile.TemporaryDirectory() as tmp:
        return _write_and_measure(Path(tmp))


@torch.inference_mode()
def measure_cpu_latency(
    model: nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    *,
    warmup_runs: int = 1,
    benchmark_runs: int = 5,
    ignore_keys: tuple[str, ...] = ("idx", "labels"),
) -> LatencyBenchmarkResult:
    """Measure CPU inference latency over a full dataloader using Median and IQR.

    Args:
        model: PyTorch model to benchmark on CPU.
        dataloader: Reusable iterable/DataLoader yielding batch dictionaries.
        warmup_runs: Number of unmeasured warm-up passes before timing.
        benchmark_runs: Number of timed passes (must be >= 1).
        ignore_keys: Batch dictionary keys excluded from `model(**batch)`.

    Returns:
        `LatencyBenchmarkResult` with Median, IQR (Q75 - Q25), and raw run times.
    """
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}.")
    if benchmark_runs < 1:
        raise ValueError(f"benchmark_runs must be >= 1, got {benchmark_runs}.")

    model.eval()
    device = torch.device("cpu")
    model.to(device)

    def _run_once() -> float:
        start = time.perf_counter()
        for batch in dataloader:
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key not in ignore_keys
            }
            model(**inputs)
        return float(time.perf_counter() - start)

    for _ in range(warmup_runs):
        _run_once()

    runs_s = [_run_once() for _ in range(benchmark_runs)]
    arr = np.asarray(runs_s, dtype=np.float64)

    q25 = float(np.percentile(arr, 25))
    median = float(np.percentile(arr, 50))
    q75 = float(np.percentile(arr, 75))

    return LatencyBenchmarkResult(
        median_s=median,
        iqr_s=q75 - q25,
        q25_s=q25,
        q75_s=q75,
        mean_s=float(np.mean(arr)),
        min_s=float(np.min(arr)),
        max_s=float(np.max(arr)),
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
        runs_s=runs_s,
    )
