"""All figures except the SHAP ones."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from tau3mu.metrics import BAND_WEIGHTS, TPR_THRESHOLDS

FIGURE_DIR = Path("reports/figures")
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def save(figure: plt.Figure, name: str) -> None:
    """Save a figure in the report folder and close it."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_roc(labels: np.ndarray, final: np.ndarray, baseline: np.ndarray) -> None:
    """Plot both ROC curves over the bands that the weighted AUC is made of."""
    figure, axes = plt.subplots(figsize=(6.4, 4.6))
    edges = [0.0, *TPR_THRESHOLDS, 1.0]
    for lower, upper, weight in zip(edges[:-1], edges[1:], BAND_WEIGHTS, strict=True):
        axes.axhspan(lower, upper, color=TEXT, alpha=0.035 * weight, linewidth=0)
        axes.text(0.505, (lower + upper) / 2, f"weight {weight}", color=MUTED, va="center")
    for scores, color, name in (
        (final, BLUE, "final model"),
        (baseline, ORANGE, "official baseline"),
    ):
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
        axes.plot(false_positive_rate, true_positive_rate, color=color, label=name)
    axes.set(
        xlim=(0, 0.5),
        ylim=(0, 1),
        xlabel="False positive rate (real background), shown up to 0.5",
        ylabel="True positive rate (simulated signal)",
        title="ROC curve, out-of-fold, min_ANNmuon > 0.4",
    )
    axes.grid(False)
    axes.legend(loc="lower center")
    save(figure, "roc")


def plot_agreement(scores: np.ndarray, real: np.ndarray, weights: np.ndarray) -> None:
    """Compare the classifier output on real and simulated control-channel events."""
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(0, 1, 31)
    for mask, color, name in (
        (real, BLUE, "real data (sPlot weights)"),
        (~real, ORANGE, "simulation"),
    ):
        share, _ = np.histogram(scores[mask], bins=bins, weights=weights[mask])
        axes.stairs(share / np.sum(weights[mask]), bins, color=color, linewidth=2, label=name)
    axes.set(
        xlabel="Classifier output",
        ylabel="Share of events per bin",
        title="Control channel: real data and simulation",
    )
    axes.legend()
    save(figure, "agreement")


def plot_mass_sculpting(
    masses: np.ndarray, scores: np.ndarray, working_points: list[dict[str, float]]
) -> None:
    """Compare the background mass spectrum before and after cuts on the classifier."""
    figure, panels = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    bins = np.linspace(1600, 1950, 15)
    centres = (bins[:-1] + bins[1:]) / 2
    before = np.histogram(masses, bins=bins)[0] / len(masses)
    for axes, point in zip(panels, working_points, strict=True):
        passed = scores > point["cut"]
        counts = np.histogram(masses[passed], bins=bins)[0]
        total = max(int(counts.sum()), 1)
        axes.stairs(before, bins, color=MUTED, linewidth=1.5, label="before the cut")
        axes.errorbar(
            centres,
            counts / total,
            yerr=np.sqrt(counts) / total,
            fmt="o",
            color=BLUE,
            markersize=5,
            linewidth=1.5,
            label="after the cut",
        )
        percent = round(100 * point["signal_efficiency"])
        axes.set(
            title=f"{percent}% signal efficiency\n{passed.sum()} of {len(masses)} events left",
            xlabel="Reconstructed mass [MeV/c²]",
        )
    panels[0].set_ylabel("Share of events per bin")
    panels[0].set_ylim(bottom=0)
    panels[-1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(figure, "mass_sculpting")


def plot_efficiencies(points: list[dict]) -> None:
    """Compare the efficiency on real and simulated control-channel events."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
    positions = np.arange(len(points))
    series = (("real", -0.08, BLUE, "real data"), ("simulated", 0.08, ORANGE, "simulation"))
    for key, shift, color, name in series:
        values = [point[key]["value"] for point in points]
        left.plot(positions + shift, values, "o", color=color, markersize=7, label=name)
    left.set(ylim=(0, 1), title="Efficiency in the control channel")
    left.legend(loc="upper left")

    ratios = [point["ratio"]["value"] for point in points]
    errors = [1.96 * point["ratio"]["error"] for point in points]
    right.axhline(1, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    right.errorbar(positions, ratios, yerr=errors, fmt="o", color=BLUE, markersize=7)
    right.set(ylim=(0.9, 1.1), title="Ratio real data / simulation, 95% intervals")

    names = [f"{round(100 * point['signal_efficiency'])}%" for point in points]
    for axes in (left, right):
        axes.set_xticks(positions, names)
        axes.set_xlim(-0.5, len(points) - 0.5)
        axes.set_xlabel("Efficiency of the cut on simulated tau signal")
        axes.grid(False, axis="x")
    figure.tight_layout()
    save(figure, "efficiency")
