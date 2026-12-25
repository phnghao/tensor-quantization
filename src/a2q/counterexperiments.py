"""Counter-experiment helpers for spatial outlier distribution."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch

from a2q.int8_pc import quantize_int8_per_channel


def _pt_fake_quantize(weight: torch.Tensor, qmax: int) -> torch.Tensor:
    w = weight.detach().to(torch.float32)
    absmax = w.abs().max()
    if float(absmax) == 0.0:
        return torch.zeros_like(w)
    scale = absmax / float(qmax)
    return torch.round(w / scale).clamp(-qmax, qmax) * scale


def spread_row_sweep(
    weight: torch.Tensor,
    *,
    spread_row_counts: list[int],
    kappa: float = 10.0,
    seed: int = 42,
    qmax: int = 127,
) -> list[dict[str, Any]]:
    """CX2: distribute a fixed number of large entries over varying row counts.

    Each selected row receives one outlier, in a deterministic column. The clean
    matrix's maximum absolute value is the reference magnitude.
    """
    if weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("weight must be a non-empty 2D tensor")
    rows, cols = weight.shape
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    clean = weight.detach().to(torch.float32)
    absmax = float(clean.abs().max())
    if absmax == 0:
        raise ValueError("weight must contain a non-zero value")
    output = []
    for count in spread_row_counts:
        if count < 1 or count > rows:
            raise ValueError(f"spread row count {count} outside [1, {rows}]")
        gen = torch.Generator(device="cpu").manual_seed(seed + int(count))
        selected_rows = torch.randperm(rows, generator=gen)[:count]
        contaminated = clean.clone()
        for r in selected_rows.tolist():
            c = int(torch.randint(cols, (1,), generator=gen).item())
            old = float(contaminated[r, c])
            contaminated[r, c] = (-1.0 if old < 0 else 1.0) * kappa * absmax
        pt_hat = _pt_fake_quantize(contaminated, qmax)
        pc = quantize_int8_per_channel(contaminated, dim=0, qmax=qmax)
        mse_pt = float((pt_hat - contaminated).to(torch.float64).square().mean())
        mse_pc = float((pc.w_hat - contaminated).to(torch.float64).square().mean())
        output.append({
            "spread_rows": int(count),
            "num_outliers": int(count),
            "kappa": float(kappa),
            "scale_pt": float(clean.abs().max()) * float(kappa) / qmax,
            "mean_scale_pc": float(pc.scales.mean()),
            "max_scale_pc": float(pc.scales.max()),
            "mse_pt": mse_pt,
            "mse_pc": mse_pc,
            "pt_over_pc_mse": mse_pt / mse_pc if mse_pc > 0 else None,
        })
    return output


def same_column_axis_comparison(
    weight: torch.Tensor,
    *,
    num_outliers: int = 8,
    kappa: float = 10.0,
    seed: int = 42,
    qmax: int = 127,
) -> dict[str, Any]:
    """CX3: test whether dim=0 channel quantization handles same-column outliers."""
    if weight.ndim != 2 or not 1 <= num_outliers <= weight.shape[0]:
        raise ValueError("weight must be 2D and num_outliers must fit its rows")
    clean = weight.detach().to(torch.float32)
    absmax = float(clean.abs().max())
    if absmax == 0 or kappa <= 0:
        raise ValueError("weight must be nonzero and kappa positive")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    col = int(torch.randint(weight.shape[1], (1,), generator=gen).item())
    rows = torch.randperm(weight.shape[0], generator=gen)[:num_outliers]
    contaminated = clean.clone()
    for r in rows.tolist():
        old = float(contaminated[r, col])
        contaminated[r, col] = (-1.0 if old < 0 else 1.0) * kappa * absmax
    results = {}
    for label, dim in (("pt", None), ("pc_dim0", 0), ("pc_axis1", 1)):
        if dim is None:
            reconstructed = _pt_fake_quantize(contaminated, qmax)
        else:
            reconstructed = quantize_int8_per_channel(
                contaminated, dim=dim, qmax=qmax
            ).w_hat
        results[label] = float(
            (reconstructed - contaminated).to(torch.float64).square().mean()
        )
    return {
        "outlier_column": col,
        "outlier_rows": rows.tolist(),
        "kappa": float(kappa),
        "mse_pt": results["pt"],
        "mse_pc_dim0": results["pc_dim0"],
        "mse_pc_axis1": results["pc_axis1"],
    }

def save_cx2_results(
    results: list[dict[str, Any]],
    output_dir: str | Path = "results/tables",
) -> Path:
    """Save CX2 sweep results to CSV."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / "cx2_spread_rows.csv"

    if not results:
        raise ValueError("CX2 results cannot be empty")

    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    return file_path


def save_cx3_results(
    result: dict[str, Any],
    output_dir: str | Path = "results/tables",
) -> Path:
    """Save CX3 same-column comparison results to CSV."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / "cx3_same_column.csv"

    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)

    return file_path