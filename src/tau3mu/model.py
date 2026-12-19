"""The two classifiers, their cross-validation and the final fit."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from tau3mu.features import feature_table

N_FOLDS = 5
MAX_TREES = 3000
EARLY_STOPPING_ROUNDS = 50

Classifier = GradientBoostingClassifier | XGBClassifier


@dataclass
class CrossValidation:
    """Out-of-fold predictions, and the number of trees for a fit on all events."""

    predictions: np.ndarray
    n_trees: int


def make_baseline() -> GradientBoostingClassifier:
    """Return the official baseline classifier of the competition."""
    return GradientBoostingClassifier(
        n_estimators=40,
        learning_rate=0.01,
        subsample=0.7,
        min_samples_leaf=10,
        max_depth=7,
        random_state=11,
    )


def make_xgboost(
    n_trees: int, seed: int, early_stopping_rounds: int | None = None
) -> XGBClassifier:
    """Return the main classifier. These settings are common defaults and were not tuned."""
    return XGBClassifier(
        tree_method="hist",
        n_estimators=n_trees,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        n_jobs=8,
    )


def predict(model: Classifier, inputs: pd.DataFrame) -> np.ndarray:
    """Return the predicted signal probability of each event."""
    return model.predict_proba(inputs)[:, 1].astype(float)


def cross_validate(
    events: pd.DataFrame,
    names: list[str],
    seed: int = 0,
    baseline: bool = False,
    ablation_only: Iterable[str] = (),
) -> CrossValidation:
    """Predict every training event with a model that never saw it.

    XGBoost decides how many trees to grow by early stopping. For that, it sets aside 20% of
    the training folds. The fold being predicted plays no part in this decision.
    """
    inputs = feature_table(events, names, ablation_only)
    labels = events["signal"].to_numpy()
    predictions = np.zeros(len(events))
    tree_counts = []

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for train_rows, test_rows in folds.split(inputs, labels):
        if baseline:
            model = make_baseline()
            model.fit(inputs.iloc[train_rows], labels[train_rows])
            tree_counts.append(model.n_estimators)
        else:
            fit_rows, stop_rows = train_test_split(
                train_rows, test_size=0.2, stratify=labels[train_rows], random_state=seed
            )
            model = make_xgboost(MAX_TREES, seed, EARLY_STOPPING_ROUNDS)
            model.fit(
                inputs.iloc[fit_rows],
                labels[fit_rows],
                eval_set=[(inputs.iloc[stop_rows], labels[stop_rows])],
                verbose=False,
            )
            tree_counts.append(model.best_iteration + 1)
        predictions[test_rows] = predict(model, inputs.iloc[test_rows])

    return CrossValidation(predictions, n_trees=round(float(np.mean(tree_counts))))


def fit_all(
    events: pd.DataFrame,
    names: list[str],
    n_trees: int,
    seed: int = 0,
    baseline: bool = False,
    ablation_only: Iterable[str] = (),
) -> Classifier:
    """Fit a model on all training events, with a fixed number of trees."""
    inputs = feature_table(events, names, ablation_only)
    model = make_baseline() if baseline else make_xgboost(n_trees, seed)
    model.fit(inputs, events["signal"].to_numpy())
    return model
