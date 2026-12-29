"""The SQL script must keep up with the dataset's columns."""

import re

from churn.config import ROOT
from churn.data import load_raw

SQL = re.sub(r"--.*", "", (ROOT / "sql_data.sql").read_text(encoding="utf-8"))


def test_every_csv_column_reaches_the_split_tables():
    selects = " ".join(re.findall(r"\) AS\s+SELECT(.*?)FROM raw_telco_data", SQL, flags=re.S))
    names = re.findall(r"\w+", selects.replace("multiplelines", "multiple_lines"))
    assert set(names) == set(load_raw().columns)
