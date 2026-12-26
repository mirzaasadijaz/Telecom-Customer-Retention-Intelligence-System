import io

import pandas as pd
import pytest

import predict as cli
from churn.predict import score_batch, to_csv_bytes
from churn.schema import SchemaError


def read(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(payload))


def test_batch_ranks_highest_risk_first(bundle, customers):
    ranked = score_batch(bundle, customers).ranked
    assert ranked["customer_id"].tolist() == ["A-1", "B-2", "C-3"]
    assert ranked["retention_priority"].tolist() == [1, 2, 3]
    assert ranked["churn_score"].is_monotonic_decreasing
    assert ranked["risk_category"].iloc[[0, -1]].tolist() == ["High", "Low"]


def test_threshold_changes_flags_but_not_scores(bundle, customers):
    low = score_batch(bundle, customers, 0.05).ranked
    high = score_batch(bundle, customers, 0.95).ranked
    assert low["flagged_for_outreach"].sum() > high["flagged_for_outreach"].sum()
    pd.testing.assert_series_equal(low["churn_score"], high["churn_score"])


def test_invalid_rows_are_reported_not_scored(bundle, customers):
    customers.loc[0, "contract"] = "Weekly"
    result = score_batch(bundle, customers)
    assert result.validation.n_rejected == 1
    assert "B-2" not in set(result.ranked["customer_id"])


def test_all_rows_invalid_gives_empty_ranking(bundle, customers):
    customers["contract"] = "Weekly"
    assert score_batch(bundle, customers).ranked.empty


def test_missing_column_stops_the_batch(bundle, customers):
    with pytest.raises(SchemaError):
        score_batch(bundle, customers.drop(columns="tenure"))


def test_export_round_trip_and_top_n(bundle, customers):
    ranked = score_batch(bundle, customers).ranked
    exported = read(to_csv_bytes(ranked, 2))
    assert exported["customer_id"].tolist() == ["A-1", "B-2"]
    assert exported.columns.tolist() == ranked.columns.tolist()
    assert len(read(to_csv_bytes(ranked, 100))) == 3
    with pytest.raises(ValueError):
        to_csv_bytes(ranked, 0)


@pytest.mark.parametrize("text", ["=1+1", "+1", "-1", "@SUM(A1)", " =1"])
def test_export_neutralises_spreadsheet_formulas(bundle, customers, text):
    customers.loc[2, "customer_id"] = text
    exported = read(to_csv_bytes(score_batch(bundle, customers).ranked))
    assert exported.loc[0, "customer_id"] == "'" + text.strip()


def test_cli_writes_top_n(tmp_path, customers):
    source, target = tmp_path / "in.csv", tmp_path / "out" / "ranked.csv"
    customers.to_csv(source, index=False)
    assert cli.main([str(source), str(target), "--top", "2"]) == 0
    assert len(pd.read_csv(target)) == 2


def test_cli_refuses_invalid_rows_unless_told(tmp_path, customers, capsys):
    customers.loc[0, "contract"] = "Weekly"
    source, target = tmp_path / "in.csv", tmp_path / "ranked.csv"
    customers.to_csv(source, index=False)
    assert cli.main([str(source), str(target)]) == 1
    assert not target.exists()
    assert "B-2" not in capsys.readouterr().err  # customer IDs stay out of logs
    assert cli.main([str(source), str(target), "--skip-invalid"]) == 0
    assert len(pd.read_csv(target)) == 2


def test_cli_reports_bad_threshold_and_missing_file(tmp_path, customers):
    source = tmp_path / "in.csv"
    customers.to_csv(source, index=False)
    assert cli.main([str(source), str(tmp_path / "o.csv"), "--threshold", "2"]) == 1
    assert cli.main([str(tmp_path / "none.csv"), str(tmp_path / "o.csv")]) == 1
