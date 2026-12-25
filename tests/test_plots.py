
"""Unit tests for quantization plotting functions."""

import matplotlib.image as mpimg
import pytest

from a2q.plots import (
    DPI,
    plot_channel_mse,
    plot_main_highlight,
    plot_same_column_axis_comparison,
    plot_scale_vs_kappa,
    plot_spread_row_sweep,
)


def assert_png_created(path):
    assert path.exists()
    assert path.stat().st_size > 0

    image = mpimg.imread(path)
    assert image.shape[0] > 0
    assert image.shape[1] > 0


def test_plot_scale_vs_kappa(tmp_path):
    rows = [
        {
            "kappa": 1,
            "scale_pt": 0.01,
            "mean_scale_pc": 0.005,
            "max_scale_pc": 0.008,
        },
        {
            "kappa": 10,
            "scale_pt": 0.1,
            "mean_scale_pc": 0.02,
            "max_scale_pc": 0.04,
        },
    ]

    path = plot_scale_vs_kappa(
        rows, tmp_path / "scale.png"
    )
    assert_png_created(path)


def test_plot_channel_mse(tmp_path):
    rows = [
        {"channel": 0, "mse_pt": 0.02, "mse_pc": 0.005},
        {"channel": 1, "mse_pt": 0.04, "mse_pc": 0.01},
    ]

    path = plot_channel_mse(
        rows, tmp_path / "channel.png"
    )
    assert_png_created(path)


def test_plot_spread_row_sweep(tmp_path):
    rows = [
        {"spread_rows": 1, "mse_pt": 0.02, "mse_pc": 0.005},
        {"spread_rows": 2, "mse_pt": 0.03, "mse_pc": 0.01},
    ]

    path = plot_spread_row_sweep(
        rows, tmp_path / "cx2.png"
    )
    assert_png_created(path)


def test_plot_same_column_axis_comparison(tmp_path):
    rows = [
        {
            "kappa": 1,
            "mse_pt": 0.02,
            "mse_pc_dim0": 0.005,
            "mse_pc_axis1": 0.01,
        },
        {
            "kappa": 10,
            "mse_pt": 0.04,
            "mse_pc_dim0": 0.01,
            "mse_pc_axis1": 0.025,
        },
    ]

    path = plot_same_column_axis_comparison(
        rows, tmp_path / "cx3.png"
    )
    assert_png_created(path)


def test_plot_main_highlight(tmp_path):
    rows = [
        {"spread_rows": 1, "mse_pt": 0.02, "mse_pc": 0.005},
        {"spread_rows": 2, "mse_pt": 0.03, "mse_pc": 0.01},
    ]

    path = plot_main_highlight(
        rows, tmp_path / "highlight.png"
    )
    assert_png_created(path)


def test_plot_validation_and_dpi(tmp_path):
    assert DPI == 300

    with pytest.raises(ValueError):
        plot_scale_vs_kappa([], tmp_path / "scale.png")

    with pytest.raises(ValueError):
        plot_channel_mse(
            [{"channel": 0, "mse_pt": 0.02}],
            tmp_path / "channel.png",
        )

    with pytest.raises(ValueError):
        plot_spread_row_sweep([], tmp_path / "cx2.png")

    with pytest.raises(ValueError):
        plot_same_column_axis_comparison(
            [], tmp_path / "cx3.png"
        )

    with pytest.raises(ValueError):
        plot_main_highlight(
            [{"spread_rows": 1, "mse_pt": 0, "mse_pc": 0}],
            tmp_path / "highlight.png",
        )
