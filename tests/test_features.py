"""Tests that forbidden columns can never reach a model."""

import pandas as pd
import pytest

from tau3mu.features import (
    ENGINEERED,
    ENGINEERED_SOURCES,
    FORBIDDEN,
    add_engineered,
    check_features,
    data_simulation_distance,
    feature_names,
    feature_table,
    selection_half,
)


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


def test_ablation_lets_only_the_named_column_through() -> None:
    check_features(["LifeTime", "SPDhits"], ablation_only=["SPDhits"])
    with pytest.raises(ValueError, match="mass"):
        check_features(["SPDhits", "mass"], ablation_only=["SPDhits"])


def test_engineered_features_exist_and_do_not_need_forbidden_columns() -> None:
    sources = [name for names in ENGINEERED_SOURCES.values() for name in names]
    assert not set(sources) & set(FORBIDDEN)

    # Only the listed source columns are given, so this fails if any other one is used.
    events = add_engineered(pd.DataFrame({name: [1.0, 2.0] for name in sources}))
    for names in ENGINEERED.values():
        assert set(names) <= set(events.columns)


def test_engineered_minimum_and_maximum() -> None:
    sources = [name for names in ENGINEERED_SOURCES.values() for name in names]
    events = pd.DataFrame({name: [1.0] for name in sources})
    events["p0_pt"], events["p1_pt"], events["p2_pt"] = 5.0, 3.0, 4.0
    events = add_engineered(events)
    assert events["track_pt_min"].item() == 3.0
    assert events["track_pt_max"].item() == 5.0


def test_selection_half_is_reproducible_and_about_half() -> None:
    mask = selection_half(10_000)
    assert mask.mean() == pytest.approx(0.5, abs=0.02)
    assert (mask == selection_half(10_000)).all()


def test_data_simulation_distance_weights_the_real_events() -> None:
    control = pd.DataFrame({"signal": [0, 0, 1, 1], "weight": [1.0, 0.0, 1.0, 1.0]})
    # The second real event has weight zero, so only the first one counts.
    assert data_simulation_distance(control, [0.1, 0.9, 0.1, 0.1]) == pytest.approx(0.0)
