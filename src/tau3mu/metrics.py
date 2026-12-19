"""The three competition metrics, written from their definitions.

* ``weighted_auc``: how well the classifier separates signal from background.
* ``weighted_ks``: how differently it treats real data and simulation.
* ``cvm_mass_correlation``: how strongly its output depends on the reconstructed mass.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import roc_curve

TPR_THRESHOLDS = (0.2, 0.4, 0.6, 0.8)
BAND_WEIGHTS = (4, 3, 2, 1, 0)

KS_LIMIT = 0.09
CVM_LIMIT = 0.002


def weighted_auc(
    labels: ArrayLike,
    predictions: ArrayLike,
    tpr_thresholds: Sequence[float] = TPR_THRESHOLDS,
    band_weights: Sequence[float] = BAND_WEIGHTS,
) -> float:
    """Return the area under the ROC curve with a different weight per TPR band.

    The thresholds cut the ROC plot into horizontal bands. The area under the curve inside
    each band is multiplied by the weight of that band. The sum is divided by the score of
    a perfect classifier, so a perfect classifier scores 1. With the default weights a
    random classifier scores 0.7, not 0.5.

    Like the official metric, the curve is clipped at its own points and not interpolated
    at the thresholds. This makes no visible difference unless the classifier returns only
    a handful of distinct values.

    Args:
        labels: 1 for signal, 0 for background.
        predictions: Classifier output, larger means more signal-like.
        tpr_thresholds: Inner edges of the TPR bands, increasing, between 0 and 1.
        band_weights: One weight per band, so one more than there are thresholds.
    """
    if len(band_weights) != len(tpr_thresholds) + 1:
        raise ValueError("The number of band weights must be the number of thresholds plus one.")

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, predictions)
    edges = [0.0, *tpr_thresholds, 1.0]

    weighted_area = 0.0
    perfect_area = 0.0
    for lower, upper, weight in zip(edges[:-1], edges[1:], band_weights, strict=True):
        # Height of the curve inside this band: 0 below the band, upper - lower above it.
        height = np.clip(true_positive_rate, lower, upper) - lower
        weighted_area += weight * np.trapezoid(height, false_positive_rate)
        perfect_area += weight * (upper - lower)
    return float(weighted_area / perfect_area)


def weighted_ks(
    real_predictions: ArrayLike,
    simulated_predictions: ArrayLike,
    real_weights: ArrayLike,
    simulated_weights: ArrayLike,
) -> float:
    """Return the weighted Kolmogorov-Smirnov distance between real data and simulation.

    This is the largest vertical gap between the two weighted cumulative distributions of
    the classifier output. 0 means identical distributions, 1 means no overlap.

    Args:
        real_predictions: Classifier output on real control-channel data.
        simulated_predictions: Classifier output on simulated control-channel events.
        real_weights: One weight per real event.
        simulated_weights: One weight per simulated event.
    """
    real_predictions = np.asarray(real_predictions, dtype=float)
    simulated_predictions = np.asarray(simulated_predictions, dtype=float)

    # The gap can only change where an event sits, so these are the only points to check.
    points = np.unique(np.concatenate([real_predictions, simulated_predictions]))
    real_cdf = _weighted_cdf(real_predictions, real_weights, points)
    simulated_cdf = _weighted_cdf(simulated_predictions, simulated_weights, points)
    return float(np.max(np.abs(real_cdf - simulated_cdf)))


def _weighted_cdf(values: np.ndarray, weights: ArrayLike, points: np.ndarray) -> np.ndarray:
    """Return the fraction of the total weight at or below each of the sorted points."""
    weights = np.asarray(weights, dtype=float)
    if len(values) != len(weights):
        raise ValueError("Predictions and weights must have the same length.")

    position = np.searchsorted(points, values)
    weight_at_point = np.bincount(position, weights=weights, minlength=len(points))
    return np.cumsum(weight_at_point) / np.sum(weights)


def cvm_mass_correlation(
    predictions: ArrayLike,
    masses: ArrayLike,
    n_neighbours: int = 200,
    step: int = 50,
) -> float:
    """Return the Cramer-von Mises measure of how much the predictions depend on the mass.

    Events are sorted by mass, and a window of ``n_neighbours`` events slides over them in
    steps of ``step``. In each window, the distribution of the predictions is compared with
    the distribution for all events, as the mean squared gap between the two cumulative
    distributions. The result is the average over all windows.

    If predictions and mass are independent, the result is not 0 but about
    ``1 / (6 * n_neighbours)``, because a small window always fluctuates.

    Args:
        predictions: Classifier output.
        masses: Reconstructed mass of the same events.
        n_neighbours: Number of events in each mass window.
        step: Number of events the window moves each time.
    """
    predictions = np.asarray(predictions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if len(predictions) != len(masses):
        raise ValueError("Predictions and masses must have the same length.")
    n_events = len(predictions)
    if n_events < n_neighbours:
        raise ValueError(f"Need at least {n_neighbours} events, got {n_events}.")

    by_mass = predictions[np.argsort(masses, kind="stable")]

    # Replace each prediction by its rank: 0 for the smallest, n_events - 1 for the largest.
    ranks = np.empty(n_events, dtype=int)
    ranks[np.argsort(by_mass, kind="stable")] = np.arange(n_events)

    # In terms of ranks, the cumulative distribution of all events is a straight line.
    cdf_all = np.arange(1, n_events + 1) / n_events

    gaps = []
    for start in range(0, n_events - n_neighbours + 1, step):
        window = ranks[start : start + n_neighbours]
        cdf_window = np.cumsum(np.bincount(window, minlength=n_events)) / n_neighbours
        gaps.append(np.mean((cdf_all - cdf_window) ** 2))
    return float(np.mean(gaps))
