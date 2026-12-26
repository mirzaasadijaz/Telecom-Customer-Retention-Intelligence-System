import numpy as np
import pytest

from churn.evaluate import (
    apply_threshold,
    choose_threshold,
    classification_metrics,
    curve_table,
    ranking_table,
    threshold_table,
)
from churn.predict import risk_category

Y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
SCORES = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9])


def test_threshold_is_inclusive():
    assert apply_threshold([0.29, 0.3, 0.31], 0.3).tolist() == [0, 1, 1]


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.5, float("nan"), "abc"])
def test_invalid_threshold_is_rejected(value):
    with pytest.raises(ValueError):
        apply_threshold(SCORES, value)


def test_metrics_match_hand_count():
    metrics = classification_metrics(Y, apply_threshold(SCORES, 0.35))
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (3, 1, 1, 3)
    assert metrics["precision"] == metrics["recall"] == 0.75
    assert metrics["predicted_churn_rate"] == 0.5


def test_metrics_when_nobody_is_flagged():
    metrics = classification_metrics(Y, np.zeros(8, dtype=int))
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0


def test_choose_threshold_is_highest_that_meets_recall():
    table = threshold_table(Y, SCORES)
    assert table["recall"].is_monotonic_decreasing
    assert choose_threshold(table, 0.75) == pytest.approx(0.5)
    assert choose_threshold(table, 1.0) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="No threshold"):
        choose_threshold(table, 1.01)


def test_risk_bands_follow_the_threshold():
    scores = [0.1, 0.3, 0.6, 0.8]
    assert risk_category(scores, 0.3, 0.6).tolist() == ["Low", "Medium", "High", "High"]
    # A threshold above the cutoff leaves no medium band.
    assert risk_category(scores, 0.7, 0.6).tolist() == ["Low", "Low", "Low", "High"]


def test_ranking_table():
    row = ranking_table(Y, SCORES, sizes=(4, 100)).iloc[0]
    assert (row["churners_found"], row["precision"], row["lift"]) == (3, 0.75, 1.5)


def test_curves_stay_in_unit_square():
    table = curve_table(Y, {"m": SCORES})
    assert table[["x", "y"]].stack().between(0, 1).all()
