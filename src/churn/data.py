"""Load the raw dataset, describe its quality, and split it without leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config, path_for
from .schema import ID, TARGET, normalise_columns, validate


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """The CSV as shipped, with canonical column names."""
    return normalise_columns(pd.read_csv(path or path_for("data")))


def load_clean(path: Path | None = None) -> pd.DataFrame:
    """Validated customers with a 0/1 `churn` column.

    Everything here is a fixed, row-wise rule, so it learns nothing from the
    data and is safe to run before splitting.
    """
    raw = load_raw(path)
    result = validate(raw)
    if len(result.issues):
        raise ValueError(f"Training data has {len(result.issues)} invalid values")
    clean = result.valid
    if not raw[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Churn must be Yes or No on every training row")
    clean[TARGET] = (raw[TARGET] == "Yes").astype(int)
    return clean


def split_data(frame: pd.DataFrame) -> Split:
    """Stratified train / validation / test split with the configured seed."""
    config = load_config()
    test_size, validation_size = config["split"]["test"], config["split"]["validation"]
    development, test = train_test_split(
        frame, test_size=test_size, stratify=frame[TARGET], random_state=config["seed"]
    )
    train, validation = train_test_split(
        development,
        test_size=validation_size / (1 - test_size),
        stratify=development[TARGET],
        random_state=config["seed"],
    )
    return Split(train, validation, test)


def quality_report(raw: pd.DataFrame, split: Split) -> dict:
    """Facts about the raw file and the split, all JSON-serialisable."""
    total = pd.to_numeric(raw["total_charges"], errors="coerce")
    features = [column for column in raw.columns if column not in (ID, TARGET)]
    profiles = raw[features].astype(str).agg("|".join, axis=1)
    labels_per_profile = raw.groupby(profiles)[TARGET].nunique()

    outliers = {}
    for column, values in {
        "tenure": raw["tenure"],
        "monthly_charges": raw["monthly_charges"],
        "total_charges": total,
    }.items():
        q1, q3 = values.quantile([0.25, 0.75])
        fence = 1.5 * (q3 - q1)
        outliers[column] = int(((values < q1 - fence) | (values > q3 + fence)).sum())

    in_test = set(profiles.loc[split.test.index])
    in_development = set(profiles.loc[split.train.index]) | set(
        profiles.loc[split.validation.index]
    )
    return {
        "rows": len(raw),
        "columns": raw.shape[1],
        "churn_rate": float((raw[TARGET] == "Yes").mean()),
        "explicit_missing_values": int(raw.isna().sum().sum()),
        "blank_total_charges": int(total.isna().sum()),
        "blank_total_charges_max_tenure": int(raw.loc[total.isna(), "tenure"].max()),
        "duplicate_customer_ids": int(raw[ID].duplicated().sum()),
        "repeated_profiles_ignoring_id": int(raw[features].duplicated().sum()),
        "profiles_with_conflicting_churn": int((labels_per_profile > 1).sum()),
        "iqr_outliers": outliers,
        "corr_total_charges_vs_tenure_x_monthly": float(
            total.corr(raw["tenure"] * raw["monthly_charges"])
        ),
        "customer_ids_shared_between_splits": len(
            set(split.test[ID]) & (set(split.train[ID]) | set(split.validation[ID]))
        ),
        "test_profiles_also_in_development": len(in_test & in_development),
        "split_rows": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "split_churn_rate": {
            name: float(part[TARGET].mean())
            for name, part in (
                ("train", split.train),
                ("validation", split.validation),
                ("test", split.test),
            )
        },
    }
