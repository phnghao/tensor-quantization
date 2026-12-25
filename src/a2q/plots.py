
"""Publication-ready plots for Member 3 quantization experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

DEFAULT_FIGURE_DIR = Path("results/figures")
DPI = 300


def _prepare_output_path(output_path: str | Path) -> Path:
    """Create the output directory and return the target path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _validate_rows(
    rows: list[dict[str, Any]],
    required_fields: tuple[str, ...],
) -> None:
    """Validate plotting records before accessing their fields."""
    if not rows:
        raise ValueError("rows must not be empty")

    for index, row in enumerate(rows):
        missing = [field for field in required_fields if field not in row]
        if missing:
            raise ValueError(
                f"Row {index} is missing required fields: {missing}"
            )


def plot_scale_vs_kappa(
    rows: list[dict[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "scale_vs_kappa.png",
) -> Path:
    """Plot INT8-PT and INT8-PC quantization scales against kappa.

    Expected fields:
        kappa, scale_pt, mean_scale_pc

    Optional field:
        max_scale_pc
    """
    _validate_rows(
        rows,
        ("kappa", "scale_pt", "mean_scale_pc"),
    )

    path = _prepare_output_path(output_path)
    rows = sorted(rows, key=lambda row: row["kappa"])

    kappas = [float(row["kappa"]) for row in rows]
    scale_pt = [float(row["scale_pt"]) for row in rows]
    mean_scale_pc = [float(row["mean_scale_pc"]) for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(kappas, scale_pt, marker="o", label="INT8-PT")
    ax.plot(
        kappas,
        mean_scale_pc,
        marker="s",
        label="INT8-PC (dim=0, mean scale)",
    )

    if all("max_scale_pc" in row for row in rows):
        max_scale_pc = [float(row["max_scale_pc"]) for row in rows]
        ax.plot(
            kappas,
            max_scale_pc,
            marker="^",
            linestyle="--",
            label="INT8-PC (dim=0, max scale)",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Outlier magnitude factor (kappa)")
    ax.set_ylabel("Quantization scale / step size")
    ax.set_title("Quantization scale vs. outlier magnitude")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    return path


def plot_channel_mse(
    rows: list[dict[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "channel_mse.png",
) -> Path:
    """Plot PT and PC reconstruction MSE for each output channel.

    Expected fields:
        channel, mse_pt, mse_pc
    """
    _validate_rows(rows, ("channel", "mse_pt", "mse_pc"))

    path = _prepare_output_path(output_path)

    rows = sorted(rows, key=lambda row: row["channel"])
    channels = [int(row["channel"]) for row in rows]
    mse_pt = [float(row["mse_pt"]) for row in rows]
    mse_pc = [float(row["mse_pc"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.plot(channels, mse_pt, label="INT8-PT")
    ax.plot(channels, mse_pc, label="INT8-PC (dim=0)")

    ax.set_xlabel("Output channel")
    ax.set_ylabel("Weight reconstruction MSE")
    ax.set_title("Per-output-channel reconstruction error")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    return path


def plot_spread_row_sweep(
    rows: list[dict[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "cx2_spread_rows.png",
) -> Path:
    """Plot CX2 reconstruction MSE against the number of spread rows.

    Expected fields:
        spread_rows, mse_pt, mse_pc
    """
    _validate_rows(rows, ("spread_rows", "mse_pt", "mse_pc"))

    path = _prepare_output_path(output_path)
    rows = sorted(rows, key=lambda row: row["spread_rows"])

    x = [int(row["spread_rows"]) for row in rows]
    mse_pt = [float(row["mse_pt"]) for row in rows]
    mse_pc = [float(row["mse_pc"]) for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(x, mse_pt, marker="o", label="INT8-PT")
    ax.plot(x, mse_pc, marker="s", label="INT8-PC (dim=0)")

    if all(value > 0 for value in x):
        ax.set_xscale("log", base=2)

    ax.set_xlabel("Number of rows containing outliers")
    ax.set_ylabel("Weight reconstruction MSE")
    ax.set_title("CX2 — Quantization error vs. outlier spread")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    return path


def plot_same_column_axis_comparison(
    rows: dict[str, Any] | list[dict[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "cx3_same_column.png",
) -> Path:
    """Plot CX3 MSE for PT, PC dim=0 and PC dim=1.

    A dictionary produces a single-run comparison.
    A list of dictionaries produces MSE curves across kappa values.

    Expected fields:
        kappa, mse_pt, mse_pc_dim0, mse_pc_axis1
    """
    if isinstance(rows, dict):
        records = [rows]
        single_run = True
    else:
        records = rows
        single_run = False

    required = (
        "mse_pt",
        "mse_pc_dim0",
        "mse_pc_axis1",
    )

    _validate_rows(records, required)

    path = _prepare_output_path(output_path)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    if single_run:
        labels = [
            "INT8-PT",
            "INT8-PC dim=0",
            "INT8-PC dim=1",
        ]
        values = [
            float(records[0]["mse_pt"]),
            float(records[0]["mse_pc_dim0"]),
            float(records[0]["mse_pc_axis1"]),
        ]

        ax.bar(labels, values)
        ax.set_xlabel("Quantization method")
    else:
        _validate_rows(records, ("kappa",))
        records = sorted(records, key=lambda row: row["kappa"])

        kappas = [float(row["kappa"]) for row in records]

        ax.plot(
            kappas,
            [float(row["mse_pt"]) for row in records],
            marker="o",
            label="INT8-PT",
        )
        ax.plot(
            kappas,
            [float(row["mse_pc_dim0"]) for row in records],
            marker="s",
            label="INT8-PC dim=0",
        )
        ax.plot(
            kappas,
            [float(row["mse_pc_axis1"]) for row in records],
            marker="^",
            label="INT8-PC dim=1",
        )

        ax.set_xscale("log")
        ax.set_xlabel("Outlier magnitude factor (kappa)")
        ax.legend()

    ax.set_ylabel("Weight reconstruction MSE")
    ax.set_title("CX3 — Same-column outliers: axis comparison")
    ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    return path


def plot_main_highlight(
    rows: list[dict[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "main_highlight.png",
) -> Path:
    """Plot the relative MSE advantage of PC over PT in CX2.

    Positive values indicate lower MSE for PC.
    Values approaching zero indicate that the PC advantage is decreasing.

    Expected fields:
        spread_rows, mse_pt, mse_pc
    """
    _validate_rows(rows, ("spread_rows", "mse_pt", "mse_pc"))

    path = _prepare_output_path(output_path)
    rows = sorted(rows, key=lambda row: row["spread_rows"])

    x = []
    advantages = []

    for row in rows:
        mse_pt = float(row["mse_pt"])
        mse_pc = float(row["mse_pc"])

        if mse_pt <= 0:
            raise ValueError("mse_pt must be positive for relative comparison")

        x.append(int(row["spread_rows"]))
        advantages.append((mse_pt - mse_pc) / mse_pt * 100.0)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(x, advantages, marker="o", label="PC MSE advantage")
    ax.axhline(0.0, linestyle="--", label="Equal MSE")

    if all(value > 0 for value in x):
        ax.set_xscale("log", base=2)

    ax.set_xlabel("Number of rows containing outliers")
    ax.set_ylabel("PC MSE reduction relative to PT (%)")
    ax.set_title("Main result — INT8-PC advantage under outlier spreading")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    return path
