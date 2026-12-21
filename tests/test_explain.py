"""Tests for the SHAP split of a difference in log-odds, on a small synthetic sample."""

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from tau3mu.explain import log_odds_gap


@pytest.fixture
def fitted() -> tuple[XGBClassifier, pd.DataFrame]:
    """Return a small model where only the column 'useful' separates the classes."""
    rng = np.random.default_rng(0)
    inputs = pd.DataFrame(rng.normal(size=(600, 3)), columns=["useful", "noise", "group"])
    labels = (inputs["useful"] + 0.5 * rng.normal(size=600) > 0).astype(int)
    model = XGBClassifier(n_estimators=30, max_depth=3, random_state=0)
    model.fit(inputs, labels)
    return model, inputs


def test_parts_add_up_to_the_difference_in_log_odds(
    fitted: tuple[XGBClassifier, pd.DataFrame],
) -> None:
    model, inputs = fitted
    first = inputs["useful"].to_numpy() > 0.5
    gap = log_odds_gap(model, inputs, first, ~first)
    log_odds = model.predict(inputs, output_margin=True)
    expected = log_odds[first].mean() - log_odds[~first].mean()
    assert gap.sum() == pytest.approx(expected, abs=1e-4)


def test_the_feature_that_differs_between_the_groups_comes_first(
    fitted: tuple[XGBClassifier, pd.DataFrame],
) -> None:
    model, inputs = fitted
    first = inputs["useful"].to_numpy() > 0.5
    gap = log_odds_gap(model, inputs, first, ~first)
    assert gap.index[0] == "useful"
    assert list(gap.abs()) == sorted(gap.abs(), reverse=True)
