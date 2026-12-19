"""Tests for the bootstrap and the efficiencies."""

import numpy as np
import pytest

from tau3mu.uncertainty import bootstrap_error, efficiency, efficiency_ratio, with_interval


def test_bootstrap_error_of_a_mean_matches_the_formula() -> None:
    values = np.random.default_rng(0).normal(size=400)
    error = bootstrap_error(lambda rows: float(values[rows].mean()), np.zeros(400))
    assert error == pytest.approx(values.std() / np.sqrt(400), rel=0.1)


def test_bootstrap_keeps_the_size_of_each_group() -> None:
    labels = np.array([0] * 30 + [1] * 70)
    error = bootstrap_error(lambda rows: float(labels[rows].sum()), labels, n_resamples=20)
    assert error == 0.0


def test_interval_is_symmetric() -> None:
    interval = with_interval(1.0, 0.1)
    assert interval["low"] == pytest.approx(0.804)
    assert interval["high"] == pytest.approx(1.196)


def test_efficiency_uses_the_weights() -> None:
    passed = np.array([True, False, True])
    assert efficiency(passed, np.array([3.0, 2.0, -1.0])) == pytest.approx(0.5)


def test_efficiency_ratio_is_one_for_identical_samples() -> None:
    passed = np.array([True, False, True, False])
    real = np.array([True, True, False, False])
    assert efficiency_ratio(passed, np.ones(4), real) == pytest.approx(1.0)
