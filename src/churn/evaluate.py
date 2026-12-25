"""Metrics, uncertainty and threshold analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def check_threshold(threshold: float) -> float:
    """Return a usable threshold or raise. NaN and out-of-range values fail."""
    value = float(threshold)
    if not 0.0 < value < 1.0:
        raise ValueError(f"Threshold must be between 0 and 1 (exclusive), got {threshold}")
    return value


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """1 where the score is at or above the threshold."""
    return (np.asarray(scores, dtype=float) >= check_threshold(threshold)).astype(int)


def classification_metrics(y_true, predicted) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "predicted_churn_rate": float(np.mean(predicted)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def score_metrics(y_true, scores) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
    }


def full_metrics(y_true, scores, threshold: float) -> dict[str, float]:
    return {
        "threshold": float(threshold),
        **classification_metrics(y_true, apply_threshold(scores, threshold)),
        **score_metrics(y_true, scores),
    }


def threshold_table(y_true, scores, step: float = 0.01) -> pd.DataFrame:
    """Every trade-off on an evenly spaced grid of thresholds."""
    grid = np.round(np.arange(step, 1.0, step), 6)
    return pd.DataFrame(
        {"threshold": t, **classification_metrics(y_true, apply_threshold(scores, t))}
        for t in grid
    )


def choose_threshold(table: pd.DataFrame, target_recall: float) -> float:
    """Highest threshold that still reaches the target recall."""
    eligible = table.loc[table["recall"] >= target_recall, "threshold"]
    if eligible.empty:
        raise ValueError(f"No threshold reaches recall {target_recall:.0%}")
    return float(eligible.max())


def bootstrap_intervals(
    y_true, scores, threshold: float, *, seed: int, reference=None, n_resamples: int = 2000
) -> dict:
    """Percentile 95% intervals.

    With `reference` (scores, threshold) of another model, returns intervals for
    the paired difference on the same resampled customers.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(seed)
    names = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    draws = []
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y_true), len(y_true))
        values = full_metrics(y_true[rows], scores[rows], threshold)
        if reference is not None:
            other = full_metrics(y_true[rows], np.asarray(reference[0])[rows], reference[1])
            values = {name: values[name] - other[name] for name in names}
        draws.append([values[name] for name in names])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {name: [float(a), float(b)] for name, a, b in zip(names, low, high, strict=True)}


def ranking_table(y_true, scores, sizes=(50, 100, 200, 300, 500)) -> pd.DataFrame:
    """How many actual churners are inside the top-N highest scores."""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(scores), kind="stable")
    found = np.cumsum(y_true[order])
    base_rate = y_true.mean()
    return pd.DataFrame(
        {
            "top_n": n,
            "churners_found": int(found[n - 1]),
            "precision": float(found[n - 1] / n),
            "share_of_all_churners": float(found[n - 1] / y_true.sum()),
            "lift": float(found[n - 1] / n / base_rate),
        }
        for n in sizes
        if n <= len(y_true)
    )


def curve_table(y_true, models: dict[str, np.ndarray]) -> pd.DataFrame:
    """ROC and precision-recall points in long form, for the dashboard."""
    parts = []
    for name, scores in models.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        parts.append(pd.DataFrame({"model": name, "curve": "roc", "x": fpr, "y": tpr}))
        # The last point is a convention (precision 1 at recall 0), not data.
        parts.append(
            pd.DataFrame({"model": name, "curve": "pr", "x": recall[:-1], "y": precision[:-1]})
        )
    return pd.concat(parts, ignore_index=True)


def calibration_table(y_true, scores, bins: int = 10) -> pd.DataFrame:
    """Mean score against observed churn rate, in equal-sized groups."""
    frame = pd.DataFrame({"score": np.asarray(scores), "churn": np.asarray(y_true)})
    groups = pd.qcut(frame["score"], bins, labels=False, duplicates="drop")
    table = frame.groupby(groups).agg(
        customers=("churn", "size"), mean_score=("score", "mean"), observed_rate=("churn", "mean")
    )
    return table.rename_axis("bin").reset_index()


def subgroup_table(customers: pd.DataFrame, y_true, scores, threshold, columns) -> pd.DataFrame:
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    rows = []
    for column in columns:
        for value in sorted(customers[column].unique()):
            mask = (customers[column] == value).to_numpy()
            rows.append(
                {
                    "group": column,
                    "value": str(int(value)) if isinstance(value, float) else str(value),
                    "customers": int(mask.sum()),
                    "churn_rate": float(y_true[mask].mean()),
                    **full_metrics(y_true[mask], scores[mask], threshold),
                }
            )
    return pd.DataFrame(rows)
