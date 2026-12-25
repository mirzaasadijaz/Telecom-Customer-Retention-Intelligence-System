"""Score customers, rank them for retention outreach and export safely."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .artifacts import ModelBundle
from .config import load_config
from .evaluate import check_threshold
from .features import build_features
from .schema import ID, ValidationResult, validate

BANDS = ("Low", "Medium", "High")


@dataclass(frozen=True)
class BatchResult:
    ranked: pd.DataFrame
    validation: ValidationResult


def predict_scores(bundle: ModelBundle, customers: pd.DataFrame) -> np.ndarray:
    """Churn scores between 0 and 1 for already validated customers."""
    if customers.empty:
        return np.array([], dtype=float)
    return bundle.pipeline.predict_proba(build_features(customers))[:, 1]


def risk_category(scores, threshold: float, high_cutoff: float | None = None) -> np.ndarray:
    """Low is below the decision threshold; High is at or above the high cutoff."""
    threshold = check_threshold(threshold)
    if high_cutoff is None:
        high_cutoff = load_config()["risk_bands"]["high_cutoff"]
    high = max(threshold, high_cutoff)
    scores = np.asarray(scores, dtype=float)
    return np.select([scores >= high, scores >= threshold], ["High", "Medium"], default="Low")


def rank_customers(bundle: ModelBundle, customers: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Highest score first. Equal scores are ordered by customer ID."""
    scores = predict_scores(bundle, customers)
    ranked = pd.DataFrame(
        {
            ID: customers[ID].to_numpy(),
            "churn_score": scores,
            "risk_category": risk_category(scores, threshold),
            "flagged_for_outreach": scores >= threshold,
            "contract": customers["contract"].to_numpy(),
            "tenure": customers["tenure"].astype(int).to_numpy(),
            "monthly_charges": customers["monthly_charges"].to_numpy(),
        }
    ).sort_values(["churn_score", ID], ascending=[False, True], ignore_index=True)
    ranked.insert(0, "retention_priority", np.arange(1, len(ranked) + 1))
    return ranked


def score_batch(
    bundle: ModelBundle, frame: pd.DataFrame, threshold: float | None = None
) -> BatchResult:
    """Validate an uploaded table and rank every row that passes."""
    threshold = check_threshold(bundle.threshold if threshold is None else threshold)
    checked = validate(frame, max_rows=load_config()["batch"]["max_rows"])
    return BatchResult(rank_customers(bundle, checked.valid, threshold), checked)


def to_csv_bytes(frame: pd.DataFrame, top_n: int | None = None) -> bytes:
    """CSV for download.

    Text that a spreadsheet would run as a formula is prefixed with an
    apostrophe, because customer IDs come from an uploaded file.
    """
    if top_n is not None:
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        frame = frame.head(top_n)
    frame = frame.copy()
    for column in frame.columns:
        if not (pd.api.types.is_numeric_dtype(frame[column])):
            text = frame[column].astype("string")
            risky = text.str.match(r"^\s*[=+\-@\t\r]").fillna(False).astype(bool)
            frame[column] = text.mask(risky, "'" + text)
    return frame.to_csv(index=False, float_format="%.4f").encode("utf-8")
