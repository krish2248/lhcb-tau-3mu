"""Tests for the competition metrics, on synthetic data only."""

import numpy as np
import pytest

from tau3mu.metrics import cvm_mass_correlation, weighted_auc, weighted_ks


def test_weighted_auc_of_perfect_classifier_is_one() -> None:
    labels = np.array([0] * 50 + [1] * 50)
    predictions = np.linspace(0, 1, 100)
    assert weighted_auc(labels, predictions) == pytest.approx(1.0)


def test_weighted_auc_of_random_classifier_is_0_7() -> None:
    # Not 0.5: the metric rewards the low-TPR part of the curve most. On the diagonal the
    # four bands have areas 0.18, 0.14, 0.10 and 0.06, so the score is
    # (4 * 0.18 + 3 * 0.14 + 2 * 0.10 + 1 * 0.06) / (0.2 * (4 + 3 + 2 + 1)) = 0.7.
    rng = np.random.default_rng(0)
    labels = np.array([0] * 50_000 + [1] * 50_000)
    predictions = rng.uniform(size=labels.size)
    assert weighted_auc(labels, predictions) == pytest.approx(0.7, abs=0.01)


def test_weighted_auc_with_equal_band_weights_is_the_ordinary_auc() -> None:
    rng = np.random.default_rng(1)
    labels = np.array([0] * 50_000 + [1] * 50_000)
    predictions = rng.uniform(size=labels.size)
    score = weighted_auc(labels, predictions, band_weights=(1, 1, 1, 1, 1))
    assert score == pytest.approx(0.5, abs=0.01)


def test_weighted_auc_ignores_the_last_band() -> None:
    # Background that only overlaps the worst 10% of the signal sits above TPR 0.8,
    # where the weight is zero, so it costs nothing.
    signal = np.linspace(0.1, 1.0, 1000)
    background = np.full(1000, 0.15)
    labels = np.array([1] * 1000 + [0] * 1000)
    assert weighted_auc(labels, np.concatenate([signal, background])) == pytest.approx(1.0)


def test_weighted_auc_rejects_wrong_number_of_band_weights() -> None:
    with pytest.raises(ValueError, match="band weights"):
        weighted_auc([0, 1], [0.1, 0.9], tpr_thresholds=(0.5,), band_weights=(1, 1, 1))


def test_ks_of_identical_samples_is_zero() -> None:
    predictions = np.random.default_rng(2).uniform(size=500)
    weights = np.ones(500)
    assert weighted_ks(predictions, predictions, weights, weights) == pytest.approx(0.0, abs=1e-12)


def test_ks_of_separated_samples_is_one() -> None:
    assert weighted_ks([0.1, 0.2], [0.8, 0.9], [1, 1], [1, 1]) == pytest.approx(1.0)


def test_ks_small_example_by_hand() -> None:
    # After 0.2 the real-data CDF is 3/4 and the simulation CDF is 1/4.
    distance = weighted_ks([0.2, 0.6], [0.2, 0.6], [3, 1], [1, 3])
    assert distance == pytest.approx(0.5)


def test_ks_normalises_the_weights() -> None:
    rng = np.random.default_rng(3)
    real, simulated = rng.uniform(size=300), rng.beta(2, 2, size=400)
    real_weights, simulated_weights = rng.uniform(size=300), rng.uniform(size=400)
    distance = weighted_ks(real, simulated, real_weights, simulated_weights)
    rescaled = weighted_ks(real, simulated, 7 * real_weights, 0.01 * simulated_weights)
    assert rescaled == pytest.approx(distance)


def test_ks_weight_two_equals_event_counted_twice() -> None:
    weighted = weighted_ks([0.1, 0.5], [0.3, 0.7], [2, 1], [1, 1])
    repeated = weighted_ks([0.1, 0.1, 0.5], [0.3, 0.7], [1, 1, 1], [1, 1])
    assert weighted == pytest.approx(repeated)


def test_ks_does_not_change_its_inputs() -> None:
    weights = np.array([2.0, 4.0])
    weighted_ks([0.1, 0.5], [0.3, 0.7], weights, weights)
    assert weights.tolist() == [2.0, 4.0]


def test_cvm_is_small_when_predictions_do_not_depend_on_mass() -> None:
    # Even then it is not zero: 200 random events follow the overall distribution only up
    # to statistical noise, which contributes about 1 / (6 * 200) = 0.00083. A single
    # sample scatters by more than 10% around that, so average over several.
    rng = np.random.default_rng(4)
    values = []
    for _ in range(30):
        masses = rng.uniform(1700, 1850, size=5000)
        values.append(cvm_mass_correlation(rng.uniform(size=5000), masses))
    assert np.mean(values) == pytest.approx(1 / (6 * 200), rel=0.15)
    assert max(values) < 0.002


def test_cvm_is_large_when_predictions_follow_the_mass() -> None:
    masses = np.random.default_rng(5).uniform(1700, 1850, size=5000)
    predictions = (masses - 1700) / 150
    assert cvm_mass_correlation(predictions, masses) > 0.05


def test_cvm_needs_at_least_one_full_window() -> None:
    with pytest.raises(ValueError, match="at least 200"):
        cvm_mass_correlation(np.zeros(100), np.zeros(100))


def test_metrics_reject_different_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        weighted_ks([0.1, 0.2], [0.3], [1], [1])
    with pytest.raises(ValueError, match="same length"):
        cvm_mass_correlation(np.zeros(300), np.zeros(299))
