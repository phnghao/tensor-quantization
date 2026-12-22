"""Reproducible outlier injection for tensor quantization sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from a2q.model_io import clone_model, get_linear_weight, set_linear_weight

OutlierPattern = Literal["single", "row_concentrated", "spread_rows", "same_column"]

VALID_PATTERNS: tuple[OutlierPattern, ...] = (
    "single",
    "row_concentrated",
    "spread_rows",
    "same_column",
)
VALID_KAPPAS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 25.0, 100.0)


@dataclass(frozen=True)
class OutlierInjectionLog:
    """Structured record of an outlier injection event for injection_log.json."""

    layer_name: str
    pattern: OutlierPattern
    kappa: float
    seed: int
    original_absmax: float
    injected_absmax: float
    target_magnitude: float
    coordinates: list[tuple[int, int]]
    original_values: list[float]
    injected_values: list[float]
    verified: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert the log entry to a JSON-serializable dictionary."""
        return {
            "layer_name": self.layer_name,
            "pattern": self.pattern,
            "kappa": self.kappa,
            "seed": self.seed,
            "original_absmax": self.original_absmax,
            "injected_absmax": self.injected_absmax,
            "target_magnitude": self.target_magnitude,
            "num_injected": len(self.coordinates),
            "coordinates": [list(coord) for coord in self.coordinates],
            "original_values": self.original_values,
            "injected_values": self.injected_values,
            "verified": self.verified,
        }


def _select_coordinates(
    shape: tuple[int, int],
    pattern: OutlierPattern,
    *,
    num_outliers: int,
    generator: torch.Generator,
) -> list[tuple[int, int]]:
    """Select reproducible (row, col) coordinates for a 2D weight matrix."""
    rows, cols = shape
    if num_outliers <= 0:
        raise ValueError(f"num_outliers must be positive, got {num_outliers}.")

    if pattern == "single":
        r = int(torch.randint(0, rows, (1,), generator=generator).item())
        c = int(torch.randint(0, cols, (1,), generator=generator).item())
        return [(r, c)]

    if pattern == "row_concentrated":
        if num_outliers > cols:
            raise ValueError(
                f"Cannot inject {num_outliers} outliers into a single row with {cols} columns."
            )
        r = int(torch.randint(0, rows, (1,), generator=generator).item())
        col_indices = torch.randperm(cols, generator=generator)[:num_outliers].tolist()
        return [(r, int(c)) for c in sorted(col_indices)]

    if pattern == "spread_rows":
        if num_outliers > rows:
            raise ValueError(
                f"Cannot spread {num_outliers} outliers across distinct rows when rows={rows}."
            )
        row_indices = torch.randperm(rows, generator=generator)[:num_outliers].tolist()
        coords: list[tuple[int, int]] = []
        for r in sorted(row_indices):
            c = int(torch.randint(0, cols, (1,), generator=generator).item())
            coords.append((int(r), c))
        return coords

    if pattern == "same_column":
        if num_outliers > rows:
            raise ValueError(
                f"Cannot inject {num_outliers} outliers into a single column with {rows} rows."
            )
        c = int(torch.randint(0, cols, (1,), generator=generator).item())
        row_indices = torch.randperm(rows, generator=generator)[:num_outliers].tolist()
        return [(int(r), c) for r in sorted(row_indices)]

    raise ValueError(f"Unsupported pattern '{pattern}'. Expected one of {VALID_PATTERNS}.")


def verify_injection(
    clean_weight: torch.Tensor,
    contaminated_weight: torch.Tensor,
    expected_coords: list[tuple[int, int]],
    *,
    atol: float = 0.0,
) -> bool:
    """Verify that only the expected coordinates were modified after injection."""
    if clean_weight.shape != contaminated_weight.shape:
        raise ValueError(
            f"Shape mismatch: clean {tuple(clean_weight.shape)} vs "
            f"contaminated {tuple(contaminated_weight.shape)}."
        )

    diff_mask = (contaminated_weight.detach() - clean_weight.detach()).abs() > atol
    actual_coords = {
        (int(r), int(c)) for r, c in torch.nonzero(diff_mask, as_tuple=False).tolist()
    }
    expected_set = set(expected_coords)

    # Every modified coordinate must be in expected_set.
    # (If kappa == 1.0 and an entry already equals target_magnitude, diff may be 0.)
    return actual_coords.issubset(expected_set)


def inject_outliers_into_tensor(
    weight: torch.Tensor,
    *,
    pattern: OutlierPattern,
    kappa: float,
    seed: int = 42,
    num_outliers: int = 4,
    layer_name: str = "tensor",
    validate_kappa: bool = True,
) -> tuple[torch.Tensor, OutlierInjectionLog]:
    """Inject reproducible outliers into a cloned 2D weight tensor.

    Each selected entry preserves its original sign (or +1 if exactly 0.0) and is
    set to `sign * kappa * original_absmax`.

    Args:
        weight: Source 2D floating-point weight tensor (never mutated).
        pattern: Spatial pattern (`single`, `row_concentrated`, `spread_rows`, `same_column`).
        kappa: Magnitude multiplier relative to the tensor's original absmax.
        seed: Random seed for reproducible coordinate selection.
        num_outliers: Number of entries to inject (ignored for `single`, which always uses 1).
        layer_name: Identifier stored in the injection log.
        validate_kappa: If True, enforce `kappa` in `VALID_KAPPAS`.

    Returns:
        `(contaminated_weight, injection_log)`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D weight tensor, got shape {tuple(weight.shape)}.")
    if weight.numel() == 0:
        raise ValueError("Cannot inject outliers into an empty tensor.")
    if pattern not in VALID_PATTERNS:
        raise ValueError(f"Unsupported pattern '{pattern}'. Expected one of {VALID_PATTERNS}.")
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}.")
    if validate_kappa and float(kappa) not in VALID_KAPPAS:
        raise ValueError(f"kappa={kappa} is not in VALID_KAPPAS {VALID_KAPPAS}.")

    clean_w = weight.detach().clone()
    contam_w = clean_w.clone()

    original_absmax = float(clean_w.abs().max().item())
    if original_absmax == 0.0:
        raise ValueError("Cannot compute kappa-scaled outliers on an all-zero tensor.")

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    coords = _select_coordinates(
        (int(clean_w.shape[0]), int(clean_w.shape[1])),
        pattern,
        num_outliers=1 if pattern == "single" else num_outliers,
        generator=generator,
    )

    target_magnitude = float(kappa) * original_absmax
    original_values: list[float] = []
    injected_values: list[float] = []

    for r, c in coords:
        orig_val = float(clean_w[r, c].item())
        sign = -1.0 if orig_val < 0.0 else 1.0
        new_val = sign * target_magnitude
        contam_w[r, c] = new_val
        original_values.append(orig_val)
        injected_values.append(new_val)

    verified = verify_injection(clean_w, contam_w, coords)
    if not verified:
        raise RuntimeError("Outlier injection verification failed: unexpected entries modified.")

    injected_absmax = float(contam_w.abs().max().item())
    log_entry = OutlierInjectionLog(
        layer_name=layer_name,
        pattern=pattern,
        kappa=float(kappa),
        seed=int(seed),
        original_absmax=original_absmax,
        injected_absmax=injected_absmax,
        target_magnitude=target_magnitude,
        coordinates=coords,
        original_values=original_values,
        injected_values=injected_values,
        verified=verified,
    )
    return contam_w, log_entry


def inject_outliers(
    model: nn.Module,
    *,
    layer_name: str,
    pattern: OutlierPattern,
    kappa: float,
    seed: int = 42,
    num_outliers: int = 4,
    validate_kappa: bool = True,
) -> tuple[nn.Module, OutlierInjectionLog]:
    """Inject outliers into a target nn.Linear layer on a cloned copy of the model.

    Args:
        model: Source model (never mutated).
        layer_name: Exact module name of the target `nn.Linear` layer.
        pattern: Spatial pattern (`single`, `row_concentrated`, `spread_rows`, `same_column`).
        kappa: Magnitude multiplier relative to the layer's original absmax.
        seed: Random seed for reproducible coordinate selection.
        num_outliers: Number of entries to inject (ignored for `single`).
        validate_kappa: If True, enforce `kappa` in `VALID_KAPPAS`.

    Returns:
        `(contaminated_model, injection_log)`.
    """
    contaminated_model = clone_model(model)
    modules = dict(contaminated_model.named_modules())

    if layer_name not in modules:
        raise KeyError(f"Layer '{layer_name}' not found in model.")

    target_module = modules[layer_name]
    if not isinstance(target_module, nn.Linear):
        raise TypeError(
            f"Layer '{layer_name}' must be nn.Linear, got {type(target_module).__name__}."
        )

    clean_weight = get_linear_weight(target_module)
    contam_weight, log_entry = inject_outliers_into_tensor(
        clean_weight,
        pattern=pattern,
        kappa=kappa,
        seed=seed,
        num_outliers=num_outliers,
        layer_name=layer_name,
        validate_kappa=validate_kappa,
    )
    set_linear_weight(target_module, contam_weight)
    return contaminated_model, log_entry
