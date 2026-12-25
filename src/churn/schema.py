"""Input schema and validation for customer records.

Structural problems (missing columns, empty file) raise `SchemaError`.
Row-level problems are collected so callers can report them and score the rest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

ID = "customer_id"
TARGET = "churn"

YES_NO = ("No", "Yes")
ADD_ONS = (
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
)
CATEGORIES: dict[str, tuple[str, ...]] = {
    "partner": YES_NO,
    "dependents": YES_NO,
    "phone_service": YES_NO,
    "multiple_lines": YES_NO,
    "internet_service": ("DSL", "Fiber optic", "No"),
    **{name: YES_NO for name in ADD_ONS},
    "contract": ("Month-to-month", "One year", "Two year"),
    "paperless_billing": YES_NO,
    "payment_method": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}
# Hard limits reject a row; values outside the training range only warn.
NUMERIC_LIMITS = {
    "senior_citizen": (0, 1),
    "tenure": (0, 1200),
    "monthly_charges": (0, 10000),
}
TRAINING_RANGE = {"tenure": (0, 72), "monthly_charges": (18.25, 118.75)}
REQUIRED = [*NUMERIC_LIMITS, *CATEGORIES]

_ALIASES = {
    "customerid": ID,
    "seniorcitizen": "senior_citizen",
    "phoneservice": "phone_service",
    "multiplelines": "multiple_lines",
    "internetservice": "internet_service",
    "onlinesecurity": "online_security",
    "onlinebackup": "online_backup",
    "deviceprotection": "device_protection",
    "techsupport": "tech_support",
    "streamingtv": "streaming_tv",
    "streamingmovies": "streaming_movies",
    "paperlessbilling": "paperless_billing",
    "paymentmethod": "payment_method",
    "monthlycharges": "monthly_charges",
    "totalcharges": "total_charges",
}


class SchemaError(ValueError):
    """The file as a whole cannot be scored."""


@dataclass(frozen=True)
class ValidationResult:
    valid: pd.DataFrame
    issues: pd.DataFrame  # row, customer_id, column, problem
    warnings: list[str]

    @property
    def n_rejected(self) -> int:
        return int(self.issues["row"].nunique())


def read_customer_csv(source) -> pd.DataFrame:
    """Read an untrusted CSV as text. Types are checked later, column by column."""
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        # The parser message can quote file content, so it is not repeated.
        raise SchemaError("The file is not a readable UTF-8 CSV.") from error


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept `Senior Citizen`, `SeniorCitizen` and `senior_citizen` alike."""

    def canonical(name: object) -> str:
        compact = re.sub(r"[^a-z0-9]", "", str(name).lower())
        return _ALIASES.get(compact, compact)

    result = frame.copy()
    result.columns = [canonical(column) for column in frame.columns]
    duplicated = result.columns[result.columns.duplicated()].unique().tolist()
    if duplicated:
        raise SchemaError(f"Duplicate columns: {', '.join(duplicated)}")
    return result


def _canonical_category(series: pd.Series, column: str) -> pd.Series:
    lookup = {value.lower(): value for value in CATEGORIES[column]}
    if CATEGORIES[column] == YES_NO:
        # These restate internet_service / phone_service, so they carry no extra
        # information beyond "does not have the add-on".
        lookup |= {"no internet service": "No", "no phone service": "No"}
    return series.astype("string").str.strip().str.lower().map(lookup)


def validate(
    frame: pd.DataFrame, *, require_id: bool = True, max_rows: int | None = None
) -> ValidationResult:
    """Clean `frame` and split it into scoreable rows and reported problems."""
    if frame.empty:
        raise SchemaError("The file has no customer rows.")
    if max_rows is not None and len(frame) > max_rows:
        raise SchemaError(f"The file has {len(frame):,} rows; the limit is {max_rows:,}.")

    source = normalise_columns(frame).reset_index(drop=True)
    needed = ([ID] if require_id else []) + REQUIRED
    missing = [column for column in needed if column not in source.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {', '.join(missing)}")

    clean = pd.DataFrame(index=source.index)
    problems: list[pd.DataFrame] = []

    def flag(mask: pd.Series, column: str, problem: str) -> None:
        rows = mask.index[mask.fillna(False).astype(bool)]
        if len(rows):
            problems.append(pd.DataFrame({"index": rows, "column": column, "problem": problem}))

    if ID in source.columns:
        clean[ID] = source[ID].astype("string").str.strip()
        blank = clean[ID].isna() | (clean[ID] == "")
        flag(blank, ID, "missing customer ID")
        flag(clean[ID].duplicated() & ~blank, ID, "duplicate of an earlier customer ID")

    for column, (low, high) in NUMERIC_LIMITS.items():
        raw = source[column]
        values = pd.to_numeric(raw, errors="coerce").astype("float64")
        blank = raw.isna() | (raw.astype("string").str.strip() == "")
        flag(blank, column, "missing value")
        flag(values.isna() & ~blank, column, "not a number")
        flag(values.notna() & ~values.between(low, high), column, f"outside {low} to {high}")
        if column != "monthly_charges":
            flag(values.between(low, high) & (values % 1 != 0), column, "must be a whole number")
        clean[column] = values

    for column, allowed in CATEGORIES.items():
        raw = source[column]
        clean[column] = _canonical_category(raw, column)
        blank = raw.isna() | (raw.astype("string").str.strip() == "")
        flag(blank, column, "missing value")
        flag(clean[column].isna() & ~blank, column, f"must be one of: {', '.join(allowed)}")

    no_internet = clean["internet_service"] == "No"
    for column in ADD_ONS:
        flag(no_internet & (clean[column] == "Yes"), column, "Yes without internet service")
    flag(
        (clean["phone_service"] == "No") & (clean["multiple_lines"] == "Yes"),
        "multiple_lines",
        "Yes without phone service",
    )

    if problems:
        issues = pd.concat(problems).sort_values(["index", "column"], kind="stable")
        ids = clean[ID] if ID in clean else pd.Series(pd.NA, index=clean.index)
        issues.insert(0, "row", issues["index"] + 2)  # line in the CSV, header is line 1
        issues.insert(1, ID, issues["index"].map(ids))
        rejected = issues.pop("index").unique()
        issues = issues.reset_index(drop=True)
    else:
        issues, rejected = pd.DataFrame(columns=["row", ID, "column", "problem"]), []

    valid = clean.drop(index=rejected)
    # Original (non-schema) row numbers stay available through the index.
    warnings = []
    for column, (low, high) in TRAINING_RANGE.items():
        outside = int((~valid[column].between(low, high)).sum())
        if outside:
            warnings.append(
                f"{outside:,} row(s) have {column} outside the training range "
                f"({low} to {high}); their scores are extrapolations."
            )
    return ValidationResult(valid=valid, issues=issues, warnings=warnings)
