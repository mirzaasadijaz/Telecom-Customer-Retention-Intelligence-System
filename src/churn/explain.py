"""Explanations for the logistic model.

For a linear model the SHAP value of a feature (features treated as
independent) is exactly coefficient * (value - training mean), in log-odds.
Computing it directly gives the same numbers as the shap package without the
dependency. These are associations learned by the model, not causes of churn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .artifacts import ModelBundle
from .features import CATEGORICAL, NUMERIC, build_features

# One label per customer attribute. Both tenure terms belong to one attribute.
LABELS = {
    "senior_citizen": "Senior citizen",
    "tenure": "Tenure",
    "log_tenure": "Tenure",
    "monthly_charges": "Monthly charges",
    "partner": "Partner",
    "dependents": "Dependents",
    "phone_service": "Phone service",
    "multiple_lines": "Multiple lines",
    "internet_service": "Internet service",
    "online_security": "Online security",
    "online_backup": "Online backup",
    "device_protection": "Device protection",
    "tech_support": "Tech support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming movies",
    "contract": "Contract",
    "paperless_billing": "Paperless billing",
    "payment_method": "Payment method",
}


def encoded_columns(pipeline) -> list[tuple[str, str]]:
    """(source feature, encoded name) for each column the model sees."""
    names = pipeline.named_steps["prepare"].get_feature_names_out()
    return [
        (name, name)
        if name in NUMERIC
        else (max((c for c in CATEGORICAL if name.startswith(f"{c}_")), key=len), name)
        for name in names
    ]


def transformed_mean(pipeline, train: pd.DataFrame) -> list[float]:
    """Average encoded customer, stored with the model as the reference point."""
    encoded = pipeline.named_steps["prepare"].transform(build_features(train))
    return [float(value) for value in encoded.mean(axis=0)]


def contributions(bundle: ModelBundle, customers: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contribution of each attribute, one row per customer."""
    model = bundle.pipeline.named_steps["model"]
    if not isinstance(model, LogisticRegression):
        raise TypeError("Explanations are implemented for logistic regression only")
    encoded = bundle.pipeline.named_steps["prepare"].transform(build_features(customers))
    values = (encoded - np.array(bundle.metadata["reference_mean"])) * model.coef_[0]
    labels = [LABELS[source] for source, _ in encoded_columns(bundle.pipeline)]
    return pd.DataFrame(values, columns=labels, index=customers.index).T.groupby(
        level=0, sort=False
    ).sum().T


def reference_score(bundle: ModelBundle) -> float:
    """Score of the average encoded customer, where contributions are all zero."""
    model = bundle.pipeline.named_steps["model"]
    logit = model.intercept_[0] + np.dot(model.coef_[0], bundle.metadata["reference_mean"])
    return float(1 / (1 + np.exp(-logit)))


def describe_value(customer: pd.Series, label: str) -> str:
    column = next(key for key, value in LABELS.items() if value == label)
    value = customer[column]
    if column == "senior_citizen":
        return "Yes" if value else "No"
    if column == "tenure":
        return f"{int(value)} months"
    if column == "monthly_charges":
        return f"${value:,.2f}"
    return str(value)


def global_importance(bundle: ModelBundle, customers: pd.DataFrame, y, seed: int) -> pd.DataFrame:
    """Mean absolute contribution and permutation importance per attribute.

    Raw attributes are shuffled, before features are built, so that both tenure
    terms move together.
    """

    def average_precision(frame: pd.DataFrame) -> float:
        scores = bundle.pipeline.predict_proba(build_features(frame))[:, 1]
        return average_precision_score(y, scores)

    rng = np.random.default_rng(seed)
    baseline = average_precision(customers)
    impact = contributions(bundle, customers).abs().mean()
    rows = []
    for column, label in LABELS.items():
        if column == "log_tenure":
            continue
        drops = [
            baseline
            - average_precision(
                customers.assign(**{column: rng.permutation(customers[column].to_numpy())})
            )
            for _ in range(20)
        ]
        rows.append(
            {
                "attribute": label,
                "permutation_ap_drop": np.mean(drops),
                "permutation_sd": np.std(drops),
                "mean_abs_log_odds": impact[label],
            }
        )
    return pd.DataFrame(rows).sort_values(
        "permutation_ap_drop", ascending=False, ignore_index=True
    )
