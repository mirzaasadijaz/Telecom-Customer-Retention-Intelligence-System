"""Feature construction and the preprocessing step of the model pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import CATEGORIES

# gender and total_charges are left out on purpose: the ablation in
# reports/feature_ablation.csv shows neither improves cross-validated ranking.
NUMERIC = ["senior_citizen", "tenure", "log_tenure", "monthly_charges"]
CATEGORICAL = list(CATEGORIES)
FEATURES = [*NUMERIC, *CATEGORICAL]


def build_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for validated customers. Row-wise only, nothing is learned."""
    frame = customers.copy()
    # Churn falls steeply in the first months and then flattens out.
    frame["log_tenure"] = np.log1p(frame["tenure"])
    return frame[FEATURES].astype({name: object for name in CATEGORICAL})


def make_preprocessor(
    numeric: list[str] | None = None, categorical: list[str] | None = None
) -> ColumnTransformer:
    """Scaler and encoder. Fitted inside the pipeline, so on training folds only."""
    categorical = CATEGORICAL if categorical is None else categorical
    encoder = OneHotEncoder(
        categories=[list(CATEGORIES.get(name, ("Female", "Male"))) for name in categorical],
        drop="if_binary",
        sparse_output=False,
        handle_unknown="error",
    )
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC if numeric is None else numeric),
            ("categorical", encoder, categorical),
        ],
        verbose_feature_names_out=False,
    )
