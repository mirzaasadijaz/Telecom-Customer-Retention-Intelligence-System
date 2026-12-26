import pandas as pd
import pytest

from churn.artifacts import load_bundle
from churn.schema import ADD_ONS


@pytest.fixture(scope="session")
def bundle():
    """The committed model. Tests never train the real one."""
    return load_bundle()


@pytest.fixture
def customers() -> pd.DataFrame:
    """Three valid customers, from clearly risky to clearly settled."""
    base = {
        "senior_citizen": 0, "partner": "No", "dependents": "No", "phone_service": "Yes",
        "multiple_lines": "No", "paperless_billing": "Yes", "payment_method": "Electronic check",
    }
    risky = base | {"customer_id": "A-1", "tenure": 1, "contract": "Month-to-month",
                    "internet_service": "Fiber optic", "monthly_charges": 85.0,
                    **{name: "No" for name in ADD_ONS}}
    middle = base | {"customer_id": "B-2", "tenure": 14, "contract": "Month-to-month",
                     "internet_service": "DSL", "monthly_charges": 55.0,
                     **{name: "Yes" for name in ADD_ONS}}
    settled = base | {"customer_id": "C-3", "tenure": 70, "contract": "Two year",
                      "internet_service": "No", "monthly_charges": 20.0,
                      **{name: "No internet service" for name in ADD_ONS}}
    return pd.DataFrame([middle, settled, risky])
