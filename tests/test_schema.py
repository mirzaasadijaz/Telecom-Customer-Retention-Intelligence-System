import io

import pytest

from churn.schema import REQUIRED, SchemaError, normalise_columns, read_customer_csv, validate


def test_accepts_original_and_kaggle_headers(customers):
    renamed = customers.rename(
        columns={"customer_id": "customerID", "senior_citizen": "SeniorCitizen",
                 "multiple_lines": "MultipleLines", "monthly_charges": "Monthly Charges"}
    )
    assert set(normalise_columns(renamed).columns) == set(customers.columns)
    assert validate(renamed).issues.empty


def test_maps_no_internet_service_to_no(customers):
    valid = validate(customers).valid
    assert set(valid["online_security"]) == {"Yes", "No"}


@pytest.mark.parametrize("column", ["customer_id", *REQUIRED])
def test_missing_column_is_named(customers, column):
    with pytest.raises(SchemaError, match=column):
        validate(customers.drop(columns=column))


def test_empty_oversized_and_duplicate_columns(customers):
    with pytest.raises(SchemaError, match="no customer rows"):
        validate(customers.iloc[0:0])
    with pytest.raises(SchemaError, match="limit is 2"):
        validate(customers, max_rows=2)
    customers["Tenure "] = 1
    with pytest.raises(SchemaError, match="Duplicate columns: tenure"):
        validate(customers)


@pytest.mark.parametrize(
    ("column", "value", "problem"),
    [
        ("tenure", "abc", "not a number"),
        ("tenure", "", "missing value"),
        ("tenure", -1, "outside"),
        ("tenure", "inf", "outside"),
        ("tenure", 2.5, "whole number"),
        ("senior_citizen", 2, "outside"),
        ("monthly_charges", None, "missing value"),
        ("contract", "Weekly", "must be one of"),
        ("partner", "", "missing value"),
        ("customer_id", " ", "missing customer ID"),
        ("customer_id", "B-2", "duplicate"),
    ],
)
def test_bad_value_rejects_only_its_row(customers, column, value, problem):
    customers[column] = customers[column].astype(object)
    customers.loc[2, column] = value
    result = validate(customers)
    assert result.issues[["row", "column"]].values.tolist() == [[4, column]]
    assert problem in result.issues.loc[0, "problem"]
    assert len(result.valid) == 2


def test_contradictory_services_are_rejected(customers):
    customers.loc[1, "streaming_tv"] = "Yes"  # no internet service
    customers.loc[0, ["phone_service", "multiple_lines"]] = ["No", "Yes"]
    assert set(validate(customers).issues["column"]) == {"streaming_tv", "multiple_lines"}


def test_outside_training_range_warns_but_scores(customers):
    customers.loc[0, "tenure"] = 100
    result = validate(customers)
    assert len(result.valid) == 3
    assert "extrapolations" in result.warnings[0]


@pytest.mark.parametrize("content", [b"", b'a,b\n1,2\n3,4,5,6\n', b"\xff\xfe\x00\x01"])
def test_unreadable_csv_gives_a_clean_error(content):
    with pytest.raises(SchemaError, match="not a readable"):
        read_customer_csv(io.BytesIO(content))
