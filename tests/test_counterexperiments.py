
"""Unit tests for quantization counterexperiments."""

import csv

import pytest
import torch

from a2q.counterexperiments import (
    same_column_axis_comparison,
    save_cx2_results,
    save_cx3_results,
    spread_row_sweep,
)


@pytest.fixture
def sample_weight():
    return torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.2, -0.3, 0.1, 0.5],
            [-0.4, 0.2, 0.3, 0.1],
            [0.3, 0.1, -0.2, 0.4],
            [0.2, 0.4, 0.1, -0.3],
            [-0.1, 0.3, 0.2, 0.4],
        ],
        dtype=torch.float32,
    )


def test_spread_row_sweep(sample_weight):
    original = sample_weight.clone()
    counts = [1, 2, 4]

    results = spread_row_sweep(
        sample_weight,
        spread_row_counts=counts,
        kappa=10.0,
        seed=42,
    )

    assert len(results) == len(counts)
    assert [row["spread_rows"] for row in results] == counts
    assert all(row["num_outliers"] == row["spread_rows"] for row in results)
    assert all(row["mse_pt"] >= 0 and row["mse_pc"] >= 0 for row in results)
    assert results == spread_row_sweep(
        sample_weight,
        spread_row_counts=counts,
        kappa=10.0,
        seed=42,
    )
    torch.testing.assert_close(sample_weight, original)


def test_spread_row_sweep_validation(sample_weight):
    with pytest.raises(ValueError):
        spread_row_sweep(torch.ones(3), spread_row_counts=[1])

    with pytest.raises(ValueError):
        spread_row_sweep(
            sample_weight, spread_row_counts=[1], kappa=0
        )

    with pytest.raises(ValueError):
        spread_row_sweep(
            sample_weight, spread_row_counts=[100]
        )

    with pytest.raises(ValueError):
        spread_row_sweep(
            torch.zeros(3, 4), spread_row_counts=[1]
        )


def test_same_column_axis_comparison(sample_weight):
    original = sample_weight.clone()

    result = same_column_axis_comparison(
        sample_weight,
        num_outliers=3,
        seed=42,
    )

    assert set(result) == {
        "outlier_column",
        "outlier_rows",
        "kappa",
        "mse_pt",
        "mse_pc_dim0",
        "mse_pc_axis1",
    }
    assert len(result["outlier_rows"]) == 3
    assert len(set(result["outlier_rows"])) == 3
    assert 0 <= result["outlier_column"] < sample_weight.shape[1]
    assert all(result[key] >= 0 for key in (
        "mse_pt", "mse_pc_dim0", "mse_pc_axis1"
    ))

    repeated = same_column_axis_comparison(
        sample_weight,
        num_outliers=3,
        seed=42,
    )
    assert result == repeated
    torch.testing.assert_close(sample_weight, original)


def test_same_column_axis_comparison_validation(sample_weight):
    with pytest.raises(ValueError):
        same_column_axis_comparison(torch.ones(3, 4, 5))

    with pytest.raises(ValueError):
        same_column_axis_comparison(
            sample_weight, num_outliers=100
        )

    with pytest.raises(ValueError):
        same_column_axis_comparison(
            sample_weight, num_outliers=2, kappa=0
        )

    with pytest.raises(ValueError):
        same_column_axis_comparison(
            torch.zeros(3, 4), num_outliers=2
        )


def test_save_cx2_results(tmp_path, sample_weight):
    results = spread_row_sweep(
        sample_weight,
        spread_row_counts=[1, 2, 3],
    )

    path = save_cx2_results(results, tmp_path)

    assert path.name == "cx2_spread_rows.csv"
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert int(rows[0]["spread_rows"]) == 1

    with pytest.raises(ValueError):
        save_cx2_results([], tmp_path)


def test_save_cx3_results(tmp_path, sample_weight):
    result = same_column_axis_comparison(
        sample_weight, num_outliers=3
    )

    path = save_cx3_results(result, tmp_path)

    assert path.name == "cx3_same_column.csv"
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert int(rows[0]["outlier_column"]) == result["outlier_column"]
    assert float(rows[0]["mse_pt"]) == pytest.approx(result["mse_pt"])
