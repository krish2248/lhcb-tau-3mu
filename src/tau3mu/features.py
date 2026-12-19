"""Which columns the models may use, and which of them the simulation describes well."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from tau3mu.metrics import weighted_ks

FORBIDDEN = {
    "id": "row number, carries no physics",
    "signal": "the target itself",
    "mass": "would make the classifier depend on the mass and could fake a peak",
    "production": "label that exists only for simulated signal",
    "min_ANNmuon": "not available in the test set",
    "SPDhits": "badly modelled in simulation",
}

BASELINE_FEATURES = ["LifeTime", "FlightDistance", "pt"]

# Engineered features in groups: each group is tried as a whole, in this order.
ENGINEERED = {
    "flight": ["flight_significance"],
    "IPSig": ["IPSig_min", "IPSig_max"],
    "IsoBDT": ["IsoBDT_min", "IsoBDT_max"],
    "track_Chi2Dof": ["track_Chi2Dof_min", "track_Chi2Dof_max"],
    "pt": ["track_pt_min", "track_pt_max"],
}

# The columns that each group is computed from.
ENGINEERED_SOURCES = {
    "flight": ["FlightDistance", "FlightDistanceError"],
    "IPSig": ["p0_IPSig", "p1_IPSig", "p2_IPSig"],
    "IsoBDT": ["p0_IsoBDT", "p1_IsoBDT", "p2_IsoBDT"],
    "track_Chi2Dof": ["p0_track_Chi2Dof", "p1_track_Chi2Dof", "p2_track_Chi2Dof"],
    "pt": ["p0_pt", "p1_pt", "p2_pt"],
}


def check_features(names: Iterable[str], ablation_only: Iterable[str] = ()) -> None:
    """Raise a ValueError if any of the names is a forbidden column.

    Args:
        names: Columns that a model is about to use.
        ablation_only: Forbidden columns that are let through on purpose. Only the ablation
            row that shows what ``SPDhits`` does uses this. The final model never does.
    """
    for name in names:
        if name in FORBIDDEN and name not in ablation_only:
            raise ValueError(f"'{name}' must not be a model input: {FORBIDDEN[name]}.")


def feature_names(columns: Iterable[str]) -> list[str]:
    """Return the columns that may be used as model inputs, in their original order."""
    return [column for column in columns if column not in FORBIDDEN]


def feature_table(
    events: pd.DataFrame, names: list[str], ablation_only: Iterable[str] = ()
) -> pd.DataFrame:
    """Return the model inputs for the given events.

    Every model gets its inputs from this function, so a forbidden column cannot slip in.
    """
    check_features(names, ablation_only)
    return events[names]


def add_engineered(events: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the table with the engineered features added.

    None of them combines momenta or directions of several tracks, so none of them can
    rebuild an invariant mass.
    """
    events = events.copy()

    # A real tau flies a measurable distance: compare the distance with its uncertainty.
    events["flight_significance"] = events["FlightDistance"] / events["FlightDistanceError"]

    # The least and most displaced track: in a real decay, none comes from the collision point.
    impact = events[["p0_IPSig", "p1_IPSig", "p2_IPSig"]]
    events["IPSig_min"] = impact.min(axis=1)
    events["IPSig_max"] = impact.max(axis=1)

    # One track with close neighbours is enough to suspect a random combination.
    isolation = events[["p0_IsoBDT", "p1_IsoBDT", "p2_IsoBDT"]]
    events["IsoBDT_min"] = isolation.min(axis=1)
    events["IsoBDT_max"] = isolation.max(axis=1)

    # One badly fitted track is enough to suspect a fake track.
    track_quality = events[["p0_track_Chi2Dof", "p1_track_Chi2Dof", "p2_track_Chi2Dof"]]
    events["track_Chi2Dof_min"] = track_quality.min(axis=1)
    events["track_Chi2Dof_max"] = track_quality.max(axis=1)

    # Random combinations often contain one track with very low transverse momentum.
    transverse_momentum = events[["p0_pt", "p1_pt", "p2_pt"]]
    events["track_pt_min"] = transverse_momentum.min(axis=1)
    events["track_pt_max"] = transverse_momentum.max(axis=1)
    return events


def selection_half(n_events: int, seed: int = 0) -> np.ndarray:
    """Return a mask that is True for a random half of the control-channel events.

    Features are chosen on this half only. The other half then gives an agreement check
    that had no influence on the choice.
    """
    return np.random.default_rng(seed).uniform(size=n_events) < 0.5


def data_simulation_distance(control: pd.DataFrame, values: np.ndarray) -> float:
    """Return the weighted KS distance between real data and simulation.

    Args:
        control: Control-channel events with the columns ``signal`` and ``weight``.
        values: One number per event, a feature or a classifier output.
    """
    values = np.asarray(values)
    weights = control["weight"].to_numpy()
    real = control["signal"].to_numpy() == 0
    simulated = ~real
    return weighted_ks(values[real], values[simulated], weights[real], weights[simulated])
