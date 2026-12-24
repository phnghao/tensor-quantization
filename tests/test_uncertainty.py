"""Unit tests for paired bootstrap confidence intervals."""

from __future__ import annotations

import pytest

from a2q.uncertainty import paired_bootstrap_ci


def test_paired_bootstrap_ci_is_reproducible() -> None:
    a, b = [3, 4, 5, 6], [1, 2, 3, 4]
    first = paired_bootstrap_ci(a, b, samples=500, seed=7)
    second = paired_bootstrap_ci(a, b, samples=500, seed=7)
    assert first == second
    assert first["mean_difference"] == pytest.approx(2.0)
    assert first["ci_lower"] <= 2.0 <= first["ci_upper"]


def test_paired_bootstrap_validation() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [1, 2])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [1], confidence_level=1.0)
