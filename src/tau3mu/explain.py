"""SHAP explanations of the final model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from tau3mu.plots import BLUE, MUTED, save

N_EVENTS = 5000
N_SHOWN = 15


def explain(model: XGBClassifier, inputs: pd.DataFrame) -> list[dict]:
    """Plot the SHAP values of a random sample and return the features by importance.

    The importance of a feature is its mean absolute SHAP value, in units of log-odds.
    """
    sample = inputs.sample(n=min(N_EVENTS, len(inputs)), random_state=0)
    values = shap.TreeExplainer(model).shap_values(sample)
    importance = pd.Series(np.abs(values).mean(axis=0), index=sample.columns)
    importance = importance.sort_values(ascending=False)

    plot_importance(importance)
    plot_beeswarm(values, sample)
    plot_dependence(values, sample, list(importance.index[:3]))
    return [{"feature": name, "mean_abs_shap": float(v)} for name, v in importance.items()]


def log_odds_gap(
    model: XGBClassifier, inputs: pd.DataFrame, first: np.ndarray, second: np.ndarray
) -> pd.Series:
    """Split the difference in mean log-odds between two groups of events by feature.

    The SHAP values of one event add up to its log-odds minus a constant. So the mean
    log-odds of the first group minus that of the second is exactly the sum of the
    per-feature differences returned here, largest first.

    Args:
        model: The classifier to explain.
        inputs: Its inputs for all events.
        first: Mask of the events in the first group.
        second: Mask of the events in the second group.
    """
    values = shap.TreeExplainer(model).shap_values(inputs)
    gap = values[first].mean(axis=0) - values[second].mean(axis=0)
    return pd.Series(gap, index=inputs.columns).sort_values(key=np.abs, ascending=False)


def plot_importance(importance: pd.Series) -> None:
    """Plot the mean absolute SHAP value of the most important features."""
    top = importance.head(N_SHOWN)[::-1]
    figure, axes = plt.subplots(figsize=(6.4, 4.8))
    axes.barh(top.index, top.to_numpy(), color=BLUE, height=0.6)
    axes.grid(False, axis="y")
    axes.set(xlabel="Mean |SHAP value| (log-odds)", title=f"The {len(top)} most important features")
    save(figure, "shap_bar")


def plot_beeswarm(values: np.ndarray, sample: pd.DataFrame) -> None:
    """Plot one dot per event and feature, coloured by the value of the feature."""
    # shap shifts the dots at random. A fixed seed keeps the figure reproducible.
    rng = np.random.default_rng(0)
    shap.summary_plot(
        values, sample, max_display=N_SHOWN, show=False, plot_size=(7.5, 5.5), rng=rng
    )
    save(plt.gcf(), "shap_beeswarm")


def plot_dependence(values: np.ndarray, sample: pd.DataFrame, names: list[str]) -> None:
    """Plot SHAP value against feature value for a few features.

    ``dira`` is the cosine of the angle between the flight direction and the momentum of the
    candidate. Almost all values are very close to 1, so the plot shows the angle instead.
    """
    figure, panels = plt.subplots(1, len(names), figsize=(11, 3.6))
    for axes, name in zip(panels, names, strict=True):
        shown, label = sample[name], name
        if name == "dira":
            shown, label = 1000 * np.arccos(sample[name]), "arccos(dira) [mrad]"
        axes.scatter(
            shown,
            values[:, sample.columns.get_loc(name)],
            s=5,
            color=BLUE,
            alpha=0.35,
            linewidths=0,
        )
        axes.axhline(0, color=MUTED, linewidth=1)
        # A few extreme events would squeeze all others into a corner.
        axes.set_xlim(shown.quantile(0.002), shown.quantile(0.98))
        axes.set(xlabel=label)
    panels[0].set_ylabel("SHAP value (log-odds)")
    panels[0].set_title("Above zero: pushes towards signal")
    figure.tight_layout()
    save(figure, "shap_dependence")
