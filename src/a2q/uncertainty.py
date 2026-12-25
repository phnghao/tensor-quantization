"""Paired bootstrap confidence intervals for experiment metrics."""
from __future__ import annotations

import torch


def paired_bootstrap_ci(
    values_a: list[float] | torch.Tensor,
    values_b: list[float] | torch.Tensor,
    *,
    samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap CI for the paired mean difference ``A - B``."""
    a = torch.as_tensor(values_a, dtype=torch.float64).flatten()
    b = torch.as_tensor(values_b, dtype=torch.float64).flatten()
    if a.numel() == 0 or a.numel() != b.numel():
        raise ValueError("paired inputs must be non-empty and have equal lengths")
    if samples < 1:
        raise ValueError("samples must be positive")
    if not 0.5 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0.5, 1)")
    diff = a - b
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    indices = torch.randint(diff.numel(), (samples, diff.numel()), generator=generator)
    means = diff[indices].mean(dim=1)
    alpha = (1.0 - confidence_level) / 2.0
    bounds = torch.quantile(
        means, torch.tensor([alpha, 1.0 - alpha], dtype=torch.float64)
    )
    return {"mean_difference": float(diff.mean()), "ci_lower": float(bounds[0]),
            "ci_upper": float(bounds[1]), "confidence_level": confidence_level,
            "bootstrap_samples": samples,
            "num_pairs": int(diff.numel()),
            "seed": int(seed),
    }
