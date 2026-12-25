"""Reproduce the original notebook's random forest exactly as it was trained.

Same cleaning, same unstratified 80/20 split, same settings. Kept so the
starting point of this project can be checked at any time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn.config import path_for  # noqa: E402
from churn.data import load_raw  # noqa: E402
from churn.evaluate import classification_metrics, score_metrics  # noqa: E402


def original_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    frame = raw.replace({"No internet service": "No", "No phone service": "No"})
    frame["total_charges"] = pd.to_numeric(frame["total_charges"], errors="coerce").fillna(0)
    for column in frame.columns:
        if {"Yes", "No"} <= set(frame[column].unique()) and column != "internet_service":
            frame[column] = (frame[column] == "Yes").astype(int)
    frame["gender"] = frame["gender"].map({"Female": 1, "Male": 0})
    frame = pd.get_dummies(frame, columns=["internet_service", "contract", "payment_method"])
    return frame.drop(columns=["churn", "customer_id"]), frame["churn"]


def reproduce() -> dict:
    X, y = original_features(load_raw())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    def evaluate(features, target):
        return {
            **classification_metrics(target, model.predict(features)),
            **score_metrics(target, model.predict_proba(features)[:, 1]),
        }

    return {
        "test": evaluate(X_test, y_test),
        "train": evaluate(X_train, y_train),
        "majority_baseline_accuracy": float((y_test == 0).mean()),
        "test_rows": len(y_test),
    }


if __name__ == "__main__":
    results = reproduce()
    target = path_for("reports") / "baseline_reproduction.json"
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
