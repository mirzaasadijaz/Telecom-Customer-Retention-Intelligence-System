"""Candidate models, tuning and the feature ablation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .features import CATEGORICAL, NUMERIC, build_features, make_preprocessor
from .schema import ADD_ONS, TARGET


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: BaseEstimator
    grid: dict[str, list] = field(default_factory=dict)
    original_columns: bool = False  # use the first version's feature set


EXISTING = "Existing random forest"
ORIGINAL_NUMERIC = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
ORIGINAL_CATEGORICAL = [*CATEGORICAL, "gender"]


def make_pipeline(estimator: BaseEstimator, original_columns: bool = False) -> Pipeline:
    columns = (ORIGINAL_NUMERIC, ORIGINAL_CATEGORICAL) if original_columns else ()
    return Pipeline([("prepare", make_preprocessor(*columns)), ("model", estimator)])


def original_frame(customers: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Selected features plus the two columns only the first version used."""
    frame = build_features(customers)
    source = raw.loc[customers.index]
    frame["gender"] = source["gender"].astype(object)
    frame["total_charges"] = pd.to_numeric(source["total_charges"], errors="coerce").fillna(0.0)
    return frame


def candidates(seed: int) -> list[Candidate]:
    """Ordered from simplest to most complex. Grids are deliberately small."""
    from lightgbm import LGBMClassifier  # training-only dependency

    strengths = {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    return [
        Candidate("Logistic regression", LogisticRegression(max_iter=2000), strengths),
        Candidate(
            "Logistic regression (class-weighted)",
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            strengths,
        ),
        Candidate(
            EXISTING,
            RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed),
            original_columns=True,
        ),
        Candidate(
            "Random forest (tuned)",
            RandomForestClassifier(n_estimators=300, random_state=seed),
            {
                "model__min_samples_leaf": [5, 15, 30],
                "model__max_features": ["sqrt", 0.4],
                "model__class_weight": [None, "balanced"],
            },
        ),
        Candidate(
            "Histogram gradient boosting",
            HistGradientBoostingClassifier(early_stopping=False, random_state=seed),
            {
                "model__learning_rate": [0.03, 0.06],
                "model__max_iter": [100, 200],
                "model__max_leaf_nodes": [6, 12],
            },
        ),
        Candidate(
            "LightGBM",
            LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1, deterministic=True),
            {
                "model__learning_rate": [0.03, 0.06],
                "model__n_estimators": [100, 200],
                "model__num_leaves": [6, 12],
            },
        ),
    ]


def make_cv(config: dict) -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(
        n_splits=config["cv"]["folds"],
        n_repeats=config["cv"]["repeats"],
        random_state=config["seed"],
    )


def compare_models(
    train: pd.DataFrame, raw: pd.DataFrame, config: dict, n_jobs: int = -1
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Tune every candidate on the training split only.

    Returns a table and each candidate refitted on the whole training split.
    """
    X, y = build_features(train), train[TARGET]
    rows, fitted = [], {}
    for complexity, candidate in enumerate(candidates(config["seed"])):
        search = GridSearchCV(
            make_pipeline(candidate.estimator, candidate.original_columns),
            candidate.grid,
            scoring={"ap": config["cv"]["scoring"], "roc_auc": "roc_auc"},
            refit="ap",
            cv=make_cv(config),
            n_jobs=n_jobs,
        ).fit(original_frame(train, raw) if candidate.original_columns else X, y)
        best = search.best_index_
        results = search.cv_results_
        n_folds = config["cv"]["folds"] * config["cv"]["repeats"]
        rows.append(
            {
                "model": candidate.name,
                "complexity_order": complexity,
                "cv_average_precision": results["mean_test_ap"][best],
                "cv_average_precision_se": results["std_test_ap"][best] / np.sqrt(n_folds),
                "cv_roc_auc": results["mean_test_roc_auc"][best],
                "settings_tried": len(results["params"]),
                "best_settings": ", ".join(
                    f"{key.removeprefix('model__')}={value}"
                    for key, value in search.best_params_.items()
                )
                or "fixed",
            }
        )
        fitted[candidate.name] = search.best_estimator_
    return pd.DataFrame(rows), fitted


def select_model(comparison: pd.DataFrame) -> str:
    """Simplest candidate within one standard error of the best CV score."""
    best = comparison.loc[comparison["cv_average_precision"].idxmax()]
    cutoff = best["cv_average_precision"] - best["cv_average_precision_se"]
    eligible = comparison[comparison["cv_average_precision"] >= cutoff]
    return str(eligible.sort_values("complexity_order").iloc[0]["model"])


def feature_ablation(
    train: pd.DataFrame, raw: pd.DataFrame, config: dict, n_jobs: int = -1
) -> pd.DataFrame:
    """Cross-validated effect of each feature decision, training split only."""
    frame = original_frame(train, raw)
    total = frame["total_charges"]
    frame["average_spend"] = np.where(
        frame["tenure"] > 0, total / frame["tenure"].clip(lower=1), frame["monthly_charges"]
    )
    frame["add_on_count"] = (frame[list(ADD_ONS)] == "Yes").sum(axis=1)

    original, with_gender = ORIGINAL_NUMERIC, ORIGINAL_CATEGORICAL
    sets = {
        "Original columns": (original, with_gender),
        "Original without gender": (original, CATEGORICAL),
        "Original + log tenure": ([*original, "log_tenure"], with_gender),
        "Selected (log tenure, no gender, no total charges)": (NUMERIC, CATEGORICAL),
        "Selected without monthly charges": (
            [name for name in NUMERIC if name != "monthly_charges"],
            CATEGORICAL,
        ),
        "Selected + average spend + add-on count": (
            [*NUMERIC, "average_spend", "add_on_count"],
            CATEGORICAL,
        ),
    }
    models = {
        "logistic": LogisticRegression(max_iter=2000),
        "boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=100, max_leaf_nodes=6, early_stopping=False,
            random_state=config["seed"],
        ),
    }
    rows = []
    for name, (numeric, categorical) in sets.items():
        row = {"feature_set": name}
        for label, model in models.items():
            pipeline = Pipeline(
                [("prepare", make_preprocessor(numeric, categorical)), ("model", model)]
            )
            scores = cross_validate(
                pipeline, frame, train[TARGET], cv=make_cv(config),
                scoring="average_precision", n_jobs=n_jobs,
            )["test_score"]
            row[f"{label}_cv_average_precision"] = scores.mean()
            row[f"{label}_se"] = scores.std() / np.sqrt(len(scores))
        rows.append(row)
    return pd.DataFrame(rows)
