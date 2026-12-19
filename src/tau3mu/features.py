"""Which columns the models may use."""

from collections.abc import Iterable

import pandas as pd

FORBIDDEN = {
    "id": "row number, carries no physics",
    "signal": "the target itself",
    "mass": "would make the classifier depend on the mass and could fake a peak",
    "production": "label that exists only for simulated signal",
    "min_ANNmuon": "not available in the test set",
    "SPDhits": "badly modelled in simulation",
}


def check_features(names: Iterable[str]) -> None:
    """Raise a ValueError if any of the names is a forbidden column."""
    for name in names:
        if name in FORBIDDEN:
            raise ValueError(f"'{name}' must not be a model input: {FORBIDDEN[name]}.")


def feature_names(columns: Iterable[str]) -> list[str]:
    """Return the columns that may be used as model inputs, in their original order."""
    return [column for column in columns if column not in FORBIDDEN]


def feature_table(events: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Return the model inputs for the given events.

    Every model gets its inputs from this function, so a forbidden column cannot slip in.
    """
    check_features(names)
    return events[names]
