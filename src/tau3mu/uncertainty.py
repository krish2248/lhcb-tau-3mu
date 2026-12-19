"""Statistical uncertainties from the bootstrap, and the efficiency on real data.

All intervals are ``value +- 1.96 * standard error``, where the standard error is the
standard deviation of the metric over the bootstrap samples. The more common percentile
interval is wrong here: a bootstrap sample contains many events twice, and these copies
raise the KS distance and above all the Cramer-von Mises value. This shifts all bootstrap
values up, but leaves their spread correct.
"""

from collections.abc import Callable

import numpy as np

N_RESAMPLES = 1000
Z_95 = 1.96


def bootstrap_error(
    metric: Callable[[np.ndarray], float],
    groups: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> float:
    """Return the bootstrap standard error of a metric.

    Events are drawn with replacement within each group, so the size of each group stays
    fixed (for example the number of signal and background events).

    Args:
        metric: Takes an array of row numbers and returns the metric for these rows.
        groups: Group label of each event.
        n_resamples: Number of bootstrap samples.
        seed: Seed of the random numbers.
    """
    rng = np.random.default_rng(seed)
    rows_of_group = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    values = []
    for _ in range(n_resamples):
        drawn = [rng.choice(rows, size=len(rows)) for rows in rows_of_group]
        values.append(metric(np.concatenate(drawn)))
    return float(np.std(values, ddof=1))


def with_interval(value: float, error: float) -> dict[str, float]:
    """Return the value with its standard error and 95% confidence interval."""
    return {
        "value": value,
        "error": error,
        "low": value - Z_95 * error,
        "high": value + Z_95 * error,
    }


def efficiency(passed: np.ndarray, weights: np.ndarray) -> float:
    """Return the share of the total weight that passes a cut."""
    return float(np.sum(weights[passed]) / np.sum(weights))


def efficiency_ratio(passed: np.ndarray, weights: np.ndarray, real: np.ndarray) -> float:
    """Return the efficiency on real data divided by the efficiency on simulation."""
    on_real_data = efficiency(passed[real], weights[real])
    on_simulation = efficiency(passed[~real], weights[~real])
    return on_real_data / on_simulation
