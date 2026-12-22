"""Tests for the summaries behind the interactive page, on synthetic data."""

import json

import numpy as np
import pytest

from tau3mu import site


def test_histogram_counts_every_value_inside_the_edges() -> None:
    values = np.array([0.1, 0.2, 0.6, 0.9, 1.5])
    assert site.histogram(values, np.array([0.0, 0.5, 1.0])) == [2, 2]


def test_density_has_unit_area() -> None:
    rng = np.random.default_rng(0)
    values = rng.uniform(size=1000)
    edges = np.linspace(0, 1, 21)
    heights = np.array(site.density(values, edges, np.ones(1000)))
    assert np.sum(heights * np.diff(edges)) == pytest.approx(1.0)


def test_weighted_cdf_by_hand() -> None:
    values = np.array([0.2, 0.6])
    weights = np.array([3.0, 1.0])
    assert site.weighted_cdf(values, weights, np.array([0.0, 0.2, 0.5, 0.6, 1.0])) == [
        0.0,
        0.75,
        0.75,
        1.0,
        1.0,
    ]


def test_roc_points_start_and_end_at_the_corners_and_rise() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([0, 1] * 500)
    scores = rng.normal(labels.astype(float))
    points = site.roc_points(labels, scores)
    assert points["tpr"][0] == 0.0 and points["fpr"][0] == 0.0
    assert points["tpr"][-1] == 1.0 and points["fpr"][-1] == 1.0
    assert np.all(np.diff(points["tpr"]) >= 0) and np.all(np.diff(points["fpr"]) >= 0)
    assert max(points["cut"]) <= 1.0


def test_largest_gap_finds_the_empty_interval() -> None:
    values = np.array([1.0, 2.0, 3.0, 7.0, 8.0, 20.0])
    assert site.largest_gap(values, 0, 10) == [3.0, 7.0]


def test_largest_gap_rounds_the_edges_and_needs_two_values() -> None:
    assert site.largest_gap(np.array([1.234, 5.678]), 0, 10) == [1.2, 5.7]
    with pytest.raises(ValueError, match="at least two"):
        site.largest_gap(np.array([1.0, 20.0]), 0, 10)


def test_each_roc_cut_gives_its_true_positive_rate() -> None:
    rng = np.random.default_rng(1)
    labels = np.array([0, 1] * 400)
    # Classifier outputs are probabilities, between 0 and 1.
    scores = 1 / (1 + np.exp(-rng.normal(2 * labels.astype(float) - 1)))
    points = site.roc_points(labels, scores)
    for cut, tpr in zip(points["cut"][1:-1], points["tpr"][1:-1], strict=True):
        assert np.mean(scores[labels == 1] >= cut) == pytest.approx(tpr)


def test_histogram_2d_puts_y_in_rows() -> None:
    edges = np.array([0.0, 1.0, 2.0])
    counts = site.histogram_2d(np.array([0.5]), np.array([1.5]), edges)
    assert counts == [[0.0, 0.0], [1.0, 0.0]]


def test_density_and_cdf_accept_negative_weights() -> None:
    values = np.array([0.1, 0.3, 0.6, 0.9])
    weights = np.array([2.0, -0.5, 1.0, 0.5])
    edges = np.linspace(0, 1, 5)
    heights = np.array(site.density(values, edges, weights))
    assert np.sum(heights * np.diff(edges)) == pytest.approx(1.0)
    assert heights[1] < 0
    assert site.weighted_cdf(values, weights, np.array([0.2, 0.5, 1.0])) == pytest.approx(
        [2 / 3, 1.5 / 3, 1.0]
    )


def test_pass_counts_never_exceed_all_events() -> None:
    rng = np.random.default_rng(0)
    masses = rng.uniform(1600, 1950, size=500)
    scores = rng.uniform(size=500)
    edges = np.arange(1600, 1951, 50)
    everything = np.array(site.histogram(masses, edges))
    for passed in site.pass_counts(masses, scores, [0.2, 0.8], edges):
        assert np.all(np.array(passed) <= everything)


def test_efficiencies_fall_as_the_cut_rises() -> None:
    scores = np.array([0.1, 0.4, 0.7, 0.9])
    weights = np.array([1.0, 1.0, 1.0, 1.0])
    assert site.efficiencies(scores, weights, [0.0, 0.5, 0.95]) == [1.0, 0.5, 0.0]


def test_save_refuses_a_list_of_single_events(tmp_path) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="single events"):
        site.save({"events": list(range(site.MAX_LIST_LENGTH + 1))}, tmp_path / "x.json")


def test_save_writes_small_summaries(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "x.json"
    site.save({"a": {"b": [1, 2, 3]}}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": {"b": [1, 2, 3]}}


def test_the_committed_page_data_holds_no_list_of_single_events() -> None:
    content = json.loads(site.SITE_DATA_PATH.read_text(encoding="utf-8"))
    assert site.longest_list(content) <= site.MAX_LIST_LENGTH
