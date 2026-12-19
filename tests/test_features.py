"""Tests that forbidden columns can never reach a model."""

import pandas as pd
import pytest

from tau3mu.features import FORBIDDEN, check_features, feature_names, feature_table


def test_forbidden_contains_exactly_the_agreed_columns() -> None:
    expected = {"id", "signal", "mass", "production", "min_ANNmuon", "SPDhits"}
    assert set(FORBIDDEN) == expected


@pytest.mark.parametrize("column", sorted(FORBIDDEN))
def test_every_forbidden_column_is_rejected(column: str) -> None:
    with pytest.raises(ValueError, match=column):
        check_features(["LifeTime", column])


@pytest.mark.parametrize("column", sorted(FORBIDDEN))
def test_feature_table_rejects_forbidden_columns(column: str) -> None:
    events = pd.DataFrame({"LifeTime": [1.0], column: [1.0]})
    with pytest.raises(ValueError, match=column):
        feature_table(events, ["LifeTime", column])


def test_feature_names_drops_forbidden_columns_and_keeps_order() -> None:
    columns = ["id", "pt", "SPDhits", "LifeTime", "production", "signal", "mass", "min_ANNmuon"]
    assert feature_names(columns) == ["pt", "LifeTime"]


def test_feature_table_returns_only_the_requested_columns() -> None:
    events = pd.DataFrame({"mass": [1777.0], "LifeTime": [0.1], "pt": [2.0]})
    assert list(feature_table(events, ["pt", "LifeTime"]).columns) == ["pt", "LifeTime"]


def test_feature_table_reports_missing_columns() -> None:
    with pytest.raises(KeyError, match="pt"):
        feature_table(pd.DataFrame({"LifeTime": [0.1]}), ["pt"])
