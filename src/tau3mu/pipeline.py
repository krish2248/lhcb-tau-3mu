"""The steps behind the command line: each one reads the last step's files and adds numbers."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tau3mu import data, explain, plots, report, site
from tau3mu.features import (
    BASELINE_FEATURES,
    ENGINEERED,
    ENGINEERED_SOURCES,
    add_engineered,
    data_simulation_distance,
    feature_names,
    feature_table,
    selection_half,
)
from tau3mu.metrics import CVM_LIMIT, KS_LIMIT, cvm_mass_correlation, weighted_auc
from tau3mu.model import CrossValidation, cross_validate, fit_all, predict
from tau3mu.uncertainty import (
    Z_95,
    bootstrap_error,
    efficiency,
    efficiency_ratio,
    with_interval,
)

RESULT_DIR = data.CACHE_DIR.parent / "results"
SCORES_PATH = RESULT_DIR / "out_of_fold.parquet"
MODEL_PATH = RESULT_DIR / "model.json"
REDUCED_PATH = RESULT_DIR / "without_top_feature.npz"

MIN_ANN_MUON = 0.4  # the official metric only counts training events above this value
FEATURE_KS_LIMITS = (0.09, 0.07, 0.05)
SIGNAL_EFFICIENCIES = (0.5, 0.7, 0.9)
SEEDS = (0, 1, 2, 3, 4)
# Below, around and above the tau mass [MeV]. The training background has no events between
# about 1757 and 1798 MeV. The middle region is slightly wider, with round limits.
MASS_REGIONS = {"below": (1600, 1750), "window": (1750, 1800), "above": (1800, 1950)}
SPEED_OF_LIGHT = 299.792458  # mm / ns


def is_evaluated(training: pd.DataFrame) -> np.ndarray:
    """Return a mask of the training events that the official metric counts."""
    return training["min_ANNmuon"].to_numpy() > MIN_ANN_MUON


def rebuilt_mass(events: pd.DataFrame) -> pd.Series:
    """Return momentum x lifetime / flight distance: the mass, rebuilt from other columns.

    Only a diagnostic, never a feature.
    """
    momentum = events["p0_p"] + events["p1_p"] + events["p2_p"]
    return momentum * events["LifeTime"] * SPEED_OF_LIGHT / events["FlightDistance"]


def signal_cut(signal_scores: np.ndarray, target: float) -> float:
    """Return the cut on the classifier output that keeps the target share of the signal."""
    return float(np.quantile(signal_scores, 1 - target))


def run_data() -> None:
    """Download the files if needed, cache them, and describe each one."""
    if not all((data.RAW_DIR / f"{name}.csv").exists() for name in data.REQUIRED_COLUMNS):
        data.download()
    tables = {name: data.load(name) for name in data.REQUIRED_COLUMNS}
    for name, events in tables.items():
        print(data.describe(name, events))

    summary = {"files": {}, "mass_from_other_columns": {}}
    for name, events in tables.items():
        entry = {"rows": len(events), "columns": len(events.columns)}
        if "signal" in events.columns:
            entry["signal_0"] = int((events["signal"] == 0).sum())
            entry["signal_1"] = int((events["signal"] == 1).sum())
        summary["files"][name] = entry
    control = tables["check_agreement"]
    real_weights = control.loc[control["signal"] == 0, "weight"]
    summary["negative_weight_share"] = float((real_weights < 0).mean())
    summary["evaluated_events"] = int(is_evaluated(tables["training"]).sum())

    events = tables["check_correlation"]
    rebuilt = rebuilt_mass(events)
    summary["mass_from_other_columns"] = {
        "correlation": float(np.corrcoef(rebuilt, events["mass"])[0, 1]),
        "rms_difference_mev": float((rebuilt - events["mass"]).std()),
    }
    report.update_metrics("data", summary)


def evaluate(
    name: str,
    tables: dict[str, pd.DataFrame],
    features: list[str],
    baseline: bool = False,
    ablation_only: tuple[str, ...] = (),
) -> tuple[dict, CrossValidation]:
    """Cross-validate one variant, fit it on all training events and run both checks."""
    training, control = tables["training"], tables["check_agreement"]
    labels = training["signal"].to_numpy()
    evaluated = is_evaluated(training)
    options = {"baseline": baseline, "ablation_only": ablation_only}

    result = cross_validate(training, features, **options)
    model = fit_all(training, features, result.n_trees, **options)
    control_scores = predict(model, feature_table(control, features, ablation_only))
    mass_events = tables["check_correlation"]
    mass_scores = predict(model, feature_table(mass_events, features, ablation_only))

    chosen_on = selection_half(len(control))
    row = {
        "name": name,
        "n_features": len(features),
        "weighted_auc": weighted_auc(labels[evaluated], result.predictions[evaluated]),
        "weighted_auc_all_events": weighted_auc(labels, result.predictions),
        "ks": data_simulation_distance(control, control_scores),
        "ks_selection_half": data_simulation_distance(
            control[chosen_on], control_scores[chosen_on]
        ),
        "ks_other_half": data_simulation_distance(control[~chosen_on], control_scores[~chosen_on]),
        "cvm": cvm_mass_correlation(mass_scores, mass_events["mass"]),
    }
    row["passes"] = row["ks"] < KS_LIMIT and row["cvm"] < CVM_LIMIT
    print(
        f"{name}: {len(features)} features, weighted AUC {row['weighted_auc']:.4f}, "
        f"KS {row['ks']:.4f}, CvM {row['cvm']:.5f}, passes: {row['passes']}",
        flush=True,
    )
    return row, result


def passes_on_selection_half(row: dict) -> bool:
    """Return whether a variant passes both checks, without looking at the other half."""
    return row["ks_selection_half"] < KS_LIMIT and row["cvm"] < CVM_LIMIT


def is_better(
    training: pd.DataFrame, new: CrossValidation, old: CrossValidation
) -> tuple[bool, dict[str, float]]:
    """Return whether the weighted AUC improved by more than its uncertainty.

    Both models are compared on the same bootstrap samples, so fluctuations that affect
    both of them cancel.
    """
    evaluated = is_evaluated(training)
    labels = training["signal"].to_numpy()[evaluated]
    new_scores, old_scores = new.predictions[evaluated], old.predictions[evaluated]

    def gain(rows: np.ndarray) -> float:
        """Return the gain in weighted AUC on the given rows."""
        new_auc = weighted_auc(labels[rows], new_scores[rows])
        return new_auc - weighted_auc(labels[rows], old_scores[rows])

    value = gain(np.arange(len(labels)))
    error = bootstrap_error(gain, labels, n_resamples=200)
    return value > Z_95 * error, with_interval(value, error)


def run_cv() -> None:
    """Build the ablation table and choose the features of the final model."""
    tables = {
        name: add_engineered(data.load(name))
        for name in ("training", "check_agreement", "check_correlation")
    }
    training, control = tables["training"], tables["check_agreement"]
    allowed = feature_names(data.load("training").columns)
    ablation = []

    row, baseline_result = evaluate("Official baseline", tables, BASELINE_FEATURES, baseline=True)
    ablation.append(row)
    row, _ = evaluate("XGBoost, all allowed features", tables, allowed)
    ablation.append(row)
    row, _ = evaluate(
        "XGBoost, all allowed features + SPDhits",
        tables,
        [*allowed, "SPDhits"],
        ablation_only=("SPDhits",),
    )
    ablation.append(row)

    # How well is each feature simulated? Measured on one half of the control channel.
    half = control[selection_half(len(control))]
    engineered = [name for group in ENGINEERED.values() for name in group]
    distances = {
        name: data_simulation_distance(half, half[name]) for name in [*allowed, *engineered]
    }

    # Drop badly simulated features, with three limits fixed in advance. Keep the first,
    # that is the loosest, limit for which the model passes both checks.
    for limit in FEATURE_KS_LIMITS:
        kept = [name for name in allowed if distances[name] < limit]
        row, kept_result = evaluate(f"XGBoost, features with KS < {limit}", tables, kept)
        ablation.append(row)
        if passes_on_selection_half(row):
            break
    else:
        raise RuntimeError("No limit gives a model that passes both checks.")

    # Keep a group of engineered features only if it helps, the model still passes, and the
    # columns it is computed from are well simulated themselves.
    trials = []
    for group, names in ENGINEERED.items():
        tried = [name for name in names if distances[name] < limit]
        bad_sources = [name for name in ENGINEERED_SOURCES[group] if distances[name] >= limit]
        trial = {"group": group, "tried": tried, "bad_sources": bad_sources, "kept": False}
        if tried:
            name = f"XGBoost, KS < {limit} + {' + '.join(tried)}"
            row, result = evaluate(name, tables, [*kept, *tried])
            ablation.append(row)
            trial["better"], trial["gain"] = is_better(training, result, kept_result)
            trial["passes"] = passes_on_selection_half(row)
            if trial["better"] and trial["passes"] and not bad_sources:
                trial["kept"] = True
                kept, kept_result = [*kept, *tried], result
        trials.append(trial)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(
        {"final": kept_result.predictions, "baseline": baseline_result.predictions}
    )
    scores.to_parquet(SCORES_PATH)
    report.update_metrics("ablation", ablation)
    report.update_metrics(
        "selection",
        {
            "feature_ks": distances,
            "feature_ks_limit": limit,
            "dropped": [name for name in allowed if name not in kept],
            "engineered_trials": trials,
            "final_features": kept,
            "n_trees": kept_result.n_trees,
        },
    )


def run_fit() -> None:
    """Fit the final model on all training events and save it."""
    selection = report.read_metrics()["selection"]
    training = add_engineered(data.load("training"))
    model = fit_all(training, selection["final_features"], selection["n_trees"])
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Saved the final model with {selection['n_trees']} trees.")


def load_model() -> XGBClassifier:
    """Return the final model saved by ``run_fit``."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run 'uv run tau3mu fit' first.")
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    return model


def run_checks() -> None:
    """Run both physics checks on the final model, with uncertainties and figures."""
    features = report.read_metrics()["selection"]["final_features"]
    training = data.load("training")
    control = add_engineered(data.load("check_agreement"))
    mass_events = add_engineered(data.load("check_correlation"))
    model = load_model()

    # Quality, from the out-of-fold predictions.
    evaluated = is_evaluated(training)
    labels = training["signal"].to_numpy()[evaluated]
    out_of_fold = pd.read_parquet(SCORES_PATH)[evaluated]
    scores = out_of_fold["final"].to_numpy()
    auc_error = bootstrap_error(lambda rows: weighted_auc(labels[rows], scores[rows]), labels)

    # Agreement between real data and simulation.
    real = control["signal"].to_numpy() == 0
    weights = control["weight"].to_numpy()
    control_scores = predict(model, feature_table(control, features))
    slim = control[["signal", "weight"]]
    ks_error = bootstrap_error(
        lambda rows: data_simulation_distance(slim.iloc[rows], control_scores[rows]), real
    )

    # Independence from the mass.
    masses = mass_events["mass"].to_numpy()
    mass_scores = predict(model, feature_table(mass_events, features))
    cvm_error = bootstrap_error(
        lambda rows: cvm_mass_correlation(mass_scores[rows], masses[rows]), np.zeros(len(masses))
    )

    # Efficiency on real data and on simulation. The cuts come from the simulated tau signal.
    points = []
    for target in SIGNAL_EFFICIENCIES:
        cut = signal_cut(scores[labels == 1], target)
        passed = control_scores > cut
        point = {"signal_efficiency": target, "cut": cut}
        point["background_efficiency"] = float(np.mean(scores[labels == 0] > cut))
        for name, mask in (("real", real), ("simulated", ~real)):
            kept, kept_weights = passed[mask], weights[mask]
            error = bootstrap_error(
                lambda rows, p=kept, w=kept_weights: efficiency(p[rows], w[rows]),
                np.zeros(len(kept)),
            )
            point[name] = with_interval(efficiency(kept, kept_weights), error)
        ratio_error = bootstrap_error(
            lambda rows, p=passed: efficiency_ratio(p[rows], weights[rows], real[rows]), real
        )
        point["ratio"] = with_interval(efficiency_ratio(passed, weights, real), ratio_error)
        point["pass_rate_by_mass"] = pass_rate_by_mass(masses, mass_scores > cut)
        points.append(point)

    report.update_metrics(
        "final",
        {
            "weighted_auc": with_interval(weighted_auc(labels, scores), auc_error),
            "ks": with_interval(data_simulation_distance(control, control_scores), ks_error),
            "cvm": with_interval(cvm_mass_correlation(mass_scores, masses), cvm_error),
            "working_points": points,
            "seeds": run_seeds(features),
        },
    )

    plots.plot_roc(labels, scores, out_of_fold["baseline"].to_numpy())
    plots.plot_agreement(control_scores, real, weights)
    plots.plot_mass_sculpting(masses, mass_scores, points)
    plots.plot_efficiencies(points)


def pass_rate_by_mass(masses: np.ndarray, passed: np.ndarray) -> dict[str, dict[str, float]]:
    """Return the share of background events that pass a cut, in three mass regions."""
    rates = {}
    for name, (low, high) in MASS_REGIONS.items():
        inside = (masses >= low) & (masses < high)
        rate = float(np.mean(passed[inside]))
        rates[name] = with_interval(rate, float(np.sqrt(rate * (1 - rate) / inside.sum())))
    return rates


def run_seeds(features: list[str]) -> dict[str, dict[str, float]]:
    """Repeat cross-validation, fit and checks with several seeds: mean and spread."""
    training = add_engineered(data.load("training"))
    control = add_engineered(data.load("check_agreement"))
    mass_events = add_engineered(data.load("check_correlation"))
    labels = training["signal"].to_numpy()
    evaluated = is_evaluated(training)

    results = {"weighted_auc": [], "ks": [], "cvm": []}
    for seed in SEEDS:
        result = cross_validate(training, features, seed)
        model = fit_all(training, features, result.n_trees, seed)
        control_scores = predict(model, feature_table(control, features))
        mass_scores = predict(model, feature_table(mass_events, features))
        auc = weighted_auc(labels[evaluated], result.predictions[evaluated])
        results["weighted_auc"].append(auc)
        results["ks"].append(data_simulation_distance(control, control_scores))
        results["cvm"].append(cvm_mass_correlation(mass_scores, mass_events["mass"]))
    return {
        name: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
        for name, values in results.items()
    }


def run_explain() -> None:
    """Explain the final model with SHAP values, and find where the mass tilt comes from."""
    features = report.read_metrics()["selection"]["final_features"]
    training = add_engineered(data.load("training"))
    model = load_model()
    ranking = explain.explain(model, feature_table(training, features))
    report.update_metrics("shap", ranking)
    report.update_metrics("mass_tilt", explain_mass_tilt(features, model))


def in_region(masses: np.ndarray, name: str) -> np.ndarray:
    """Return a mask of the events inside one of the mass regions."""
    low, high = MASS_REGIONS[name]
    return (masses >= low) & (masses < high)


def explain_mass_tilt(features: list[str], model: XGBClassifier) -> dict:
    """Find out why cuts keep more background at low mass than at high mass.

    Three parts, all on files and models that exist already. Nothing is fitted on the check
    files, and the final model stays as it is.

    1. SHAP values split the gap in mean log-odds between the lowest and the highest mass
       region of ``check_correlation.csv`` by feature.
    2. The out-of-fold scores show whether the training background has the same tilt.
    3. A model without the feature with the largest share shows what removing the tilt costs.
    """
    tables = {
        name: add_engineered(data.load(name))
        for name in ("training", "check_agreement", "check_correlation")
    }
    training, mass_events = tables["training"], tables["check_correlation"]
    masses = mass_events["mass"].to_numpy()
    gap = explain.log_odds_gap(
        model,
        feature_table(mass_events, features),
        in_region(masses, "below"),
        in_region(masses, "above"),
    )

    labels = training["signal"].to_numpy()
    evaluated = is_evaluated(training)
    out_of_fold = pd.read_parquet(SCORES_PATH)["final"].to_numpy()
    signal_scores = out_of_fold[evaluated & (labels == 1)]
    background = labels == 0
    background_masses = training["mass"].to_numpy()[background]
    background_scores = out_of_fold[background]
    sidebands = []
    for target in SIGNAL_EFFICIENCIES:
        passed = background_scores > signal_cut(signal_scores, target)
        sidebands.append(
            {
                "signal_efficiency": target,
                "pass_rate_by_mass": pass_rate_by_mass(background_masses, passed),
            }
        )

    top = str(gap.index[0])
    reduced = [name for name in features if name != top]
    row, result = evaluate(f"XGBoost, final features without {top}", tables, reduced)
    reduced_model = fit_all(training, reduced, result.n_trees)
    reduced_scores = predict(reduced_model, feature_table(mass_events, reduced))
    reduced_signal = result.predictions[evaluated & (labels == 1)]
    np.savez(REDUCED_PATH, out_of_fold=result.predictions, mass_scores=reduced_scores)
    reduced_points = []
    for target in SIGNAL_EFFICIENCIES:
        passed = reduced_scores > signal_cut(reduced_signal, target)
        reduced_points.append(
            {"signal_efficiency": target, "pass_rate_by_mass": pass_rate_by_mass(masses, passed)}
        )

    return {
        "log_odds_gap": float(gap.sum()),
        "by_feature": [{"feature": name, "gap": float(value)} for name, value in gap.items()],
        "training_background": sidebands,
        "without_top_feature": {
            "feature": top,
            "n_trees": result.n_trees,
            **row,
            "working_points": reduced_points,
        },
    }


def run_site() -> None:
    """Write the histograms and curves that the interactive page draws."""
    if not REDUCED_PATH.exists():
        raise FileNotFoundError(f"{REDUCED_PATH} not found. Run 'uv run tau3mu explain' first.")
    features = report.read_metrics()["selection"]["final_features"]
    raw_training = data.load("training")
    training = add_engineered(raw_training)
    control = add_engineered(data.load("check_agreement"))
    mass_events = add_engineered(data.load("check_correlation"))
    model = load_model()

    labels = training["signal"].to_numpy()
    evaluated = is_evaluated(training)
    out_of_fold = pd.read_parquet(SCORES_PATH)
    final_scores = out_of_fold["final"].to_numpy()
    reduced = np.load(REDUCED_PATH)

    # Quality: the ROC curves and the output distributions of signal and background.
    score_edges = np.linspace(0, 1, 51)
    quality = {
        "roc": {
            name: site.roc_points(labels[evaluated], out_of_fold[name].to_numpy()[evaluated])
            for name in ("final", "baseline")
        },
        "score_edges": score_edges.tolist(),
        "signal": site.histogram(final_scores[evaluated & (labels == 1)], score_edges),
        "background": site.histogram(final_scores[evaluated & (labels == 0)], score_edges),
    }

    # The shortcut in the data: the background has no events around the tau mass.
    masses = training["mass"].to_numpy()
    mass_edges = np.arange(1450, 1951, 5)
    background_masses = masses[labels == 0]
    shortcut = {
        "edges": mass_edges.tolist(),
        "signal": site.histogram(masses[labels == 1], mass_edges),
        "background": site.histogram(background_masses, mass_edges),
        "gap": site.largest_gap(background_masses, 1700, 1850),
    }

    # The hidden mass: momentum x lifetime / flight distance against the real mass.
    square_edges = np.arange(1600, 1951, 10)
    hidden = {
        "edges": square_edges.tolist(),
        "counts": site.histogram_2d(
            mass_events["mass"].to_numpy(), rebuilt_mass(mass_events).to_numpy(), square_edges
        ),
    }

    # Agreement: the classifier output on real and simulated control-channel events.
    real = control["signal"].to_numpy() == 0
    weights = control["weight"].to_numpy()
    control_scores = predict(model, feature_table(control, features))
    grid = np.linspace(0, 1, 401)
    agreement = {
        "edges": score_edges.tolist(),
        "real": site.density(control_scores[real], score_edges, weights[real]),
        "simulated": site.density(control_scores[~real], score_edges, weights[~real]),
        "grid": grid.tolist(),
        "cdf_real": site.weighted_cdf(control_scores[real], weights[real], grid),
        "cdf_simulated": site.weighted_cdf(control_scores[~real], weights[~real], grid),
    }

    # Cuts at many signal efficiencies: background mass spectra and control-channel efficiency.
    targets = [round(value, 2) for value in np.arange(0.05, 1.0001, 0.05)]
    mass_scores = predict(model, feature_table(mass_events, features))
    check_masses = mass_events["mass"].to_numpy()
    bin_edges = np.arange(1600, 1951, 10)
    final_signal = final_scores[evaluated & (labels == 1)]
    reduced_signal = reduced["out_of_fold"][evaluated & (labels == 1)]
    final_cuts = [signal_cut(final_signal, target) for target in targets]
    reduced_cuts = [signal_cut(reduced_signal, target) for target in targets]
    cuts = {
        "signal_efficiency": targets,
        "mass_edges": bin_edges.tolist(),
        "all": site.histogram(check_masses, bin_edges),
        "final": site.pass_counts(check_masses, mass_scores, final_cuts, bin_edges),
        "without_top_feature": site.pass_counts(
            check_masses, reduced["mass_scores"], reduced_cuts, bin_edges
        ),
        "real": site.efficiencies(control_scores[real], weights[real], final_cuts),
        "simulated": site.efficiencies(control_scores[~real], weights[~real], final_cuts),
    }

    content = {
        "allowed_features": feature_names(raw_training.columns),
        "quality": quality,
        "shortcut": shortcut,
        "hidden_mass": hidden,
        "agreement": agreement,
        "cuts": cuts,
    }
    site.save(report.round_floats(content))
    print(f"Saved {site.SITE_DATA_PATH}.")


def run_report() -> None:
    """Write the generated blocks of the README and the data notes."""
    report.write_blocks()
