"""Histograms and curves for the interactive page, built from the events.

The competition rules do not allow passing the data on, so the page gets only summaries:
counts in bins, points along curves and efficiencies, never a list of single events.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

SITE_DATA_PATH = Path("reports/site_data.json")
# A simple guard: no exported list may be longer than this. The smallest file has 5,514
# events, so a list of single events would be far longer. It does not limit the total size of
# nested lists, which are always bins of a histogram here.
MAX_LIST_LENGTH = 500


def histogram(
    values: np.ndarray, edges: np.ndarray, weights: np.ndarray | None = None
) -> list[float]:
    """Return the (weighted) number of values in each bin."""
    counts, _ = np.histogram(values, bins=edges, weights=weights)
    return counts.tolist()


def density(values: np.ndarray, edges: np.ndarray, weights: np.ndarray) -> list[float]:
    """Return a weighted histogram scaled to unit area, so samples of any size compare."""
    counts, _ = np.histogram(values, bins=edges, weights=weights)
    return (counts / np.sum(weights) / np.diff(edges)).tolist()


def weighted_cdf(values: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> list[float]:
    """Return the share of the total weight at or below each grid point."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    position = np.searchsorted(values[order], grid, side="right")
    below = np.where(position > 0, cumulative[np.maximum(position - 1, 0)], 0.0)
    return (below / np.sum(weights)).tolist()


def roc_points(labels: np.ndarray, scores: np.ndarray, n_points: int = 201) -> dict:
    """Return points along the ROC curve, at evenly spaced true positive rates.

    Each point also carries the cut on the classifier output that gives it, so the page can
    show where on the output distribution a point of the curve lies.
    """
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    wanted = np.linspace(0, 1, n_points)
    first_reaching = np.searchsorted(true_positive_rate, wanted).clip(0, len(thresholds) - 1)
    # Also keep the last point, so that the curve runs on to the corner (1, 1).
    index = np.unique(np.append(first_reaching, len(thresholds) - 1))
    # The first threshold of scikit-learn is infinite: nothing passes. Show it as 1.
    cuts = np.minimum(thresholds[index], 1.0)
    return {
        "fpr": false_positive_rate[index].tolist(),
        "tpr": true_positive_rate[index].tolist(),
        "cut": cuts.tolist(),
    }


def largest_gap(values: np.ndarray, low: float, high: float) -> list[float]:
    """Return the edges of the widest empty interval between sorted values in a range.

    The edges are rounded to 0.1, so that they do not repeat the exact value of one event.
    """
    inside = np.sort(values[(values >= low) & (values <= high)])
    if len(inside) < 2:
        raise ValueError(f"Need at least two values between {low} and {high} to find a gap.")
    widest = int(np.argmax(np.diff(inside)))
    return [round(float(inside[widest]), 1), round(float(inside[widest + 1]), 1)]


def pass_counts(
    masses: np.ndarray, scores: np.ndarray, cuts: list[float], edges: np.ndarray
) -> list[list[float]]:
    """Return, for each cut, how many events in each mass bin pass it."""
    return [histogram(masses[scores > cut], edges) for cut in cuts]


def efficiencies(scores: np.ndarray, weights: np.ndarray, cuts: list[float]) -> list[float]:
    """Return, for each cut, the share of the total weight that passes it."""
    total = np.sum(weights)
    return [float(np.sum(weights[scores > cut]) / total) for cut in cuts]


def histogram_2d(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> list[list[float]]:
    """Return counts on a square grid of bins; rows follow y, columns follow x."""
    counts, _, _ = np.histogram2d(y, x, bins=[edges, edges])
    return counts.tolist()


def longest_list(value: object) -> int:
    """Return the length of the longest list anywhere inside nested lists and dictionaries."""
    if isinstance(value, dict):
        return max((longest_list(item) for item in value.values()), default=0)
    if isinstance(value, list):
        return max([len(value), *(longest_list(item) for item in value)])
    return 0


def save(content: dict, path: Path = SITE_DATA_PATH) -> None:
    """Write the page data, after checking that it holds no list of single events."""
    if longest_list(content) > MAX_LIST_LENGTH:
        raise ValueError(f"A list is longer than {MAX_LIST_LENGTH}: it might hold single events.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")
