"""Tests for cross-validation and the final fit, on a small synthetic sample."""

import numpy as np
import pandas as pd
import pytest

from tau3mu.model import cross_validate, fit_all, predict


@pytest.fixture
def events() -> pd.DataFrame:
    """Return events where one feature separates the classes and one is noise."""
    rng = np.random.default_rng(0)
    signal = np.array([0, 1] * 300)
    return pd.DataFrame(
        {
            "useful": rng.normal(2 * signal),
            "noise": rng.normal(size=600),
            "SPDhits": rng.normal(size=600),
            "signal": signal,
        }
    )


@pytest.mark.parametrize("baseline", [True, False])
def test_out_of_fold_predictions_separate_the_classes(events: pd.DataFrame, baseline: bool) -> None:
    result = cross_validate(events, ["useful", "noise"], baseline=baseline)
    scores = pd.Series(result.predictions).groupby(events["signal"]).mean()
    assert scores[1] > scores[0] + 0.1
    assert result.n_trees > 0


def test_random_labels_give_no_separation(events: pd.DataFrame) -> None:
    # If a fold saw its own labels, the predictions would follow even random labels.
    labels = np.random.default_rng(1).permutation(events["signal"])
    shuffled = events.assign(signal=labels)
    result = cross_validate(shuffled, ["useful", "noise"])
    assert abs(np.corrcoef(result.predictions, labels)[0, 1]) < 0.15


def test_models_reject_forbidden_features(events: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="signal"):
        cross_validate(events, ["useful", "signal"])
    with pytest.raises(ValueError, match="SPDhits"):
        fit_all(events, ["useful", "SPDhits"], n_trees=5)


def test_same_seed_gives_the_same_model(events: pd.DataFrame) -> None:
    names = ["useful", "noise"]
    first = predict(fit_all(events, names, n_trees=20), events[names])
    second = predict(fit_all(events, names, n_trees=20), events[names])
    np.testing.assert_array_equal(first, second)
