import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.artifacts import ArtifactError, load_bundle, save_bundle
from churn.config import load_config
from churn.data import load_clean, split_data
from churn.explain import contributions, reference_score
from churn.features import FEATURES, build_features, make_preprocessor
from churn.modeling import make_pipeline, select_model
from churn.predict import predict_scores
from churn.schema import validate


@pytest.fixture(scope="module")
def split():
    return split_data(load_clean())


def test_split_is_disjoint_stratified_and_repeatable(split):
    parts = [split.train, split.validation, split.test]
    ids = [set(part["customer_id"]) for part in parts]
    assert len(set.union(*ids)) == sum(map(len, ids)) == 7043
    assert all(abs(part["churn"].mean() - 0.2654) < 0.001 for part in parts)
    assert split_data(load_clean()).test.index.equals(split.test.index)


def test_features_exclude_target_and_id(split):
    features = build_features(split.train)
    assert list(features.columns) == FEATURES
    assert not {"churn", "customer_id", "gender", "total_charges"} & set(FEATURES)
    assert "log_tenure" not in split.train  # input is not modified


def test_preprocessor_learns_from_training_rows_only(split):
    features = build_features(split.train)
    fitted = make_preprocessor().fit(features)
    scaler = fitted.named_transformers_["numeric"]
    assert scaler.mean_[1] == pytest.approx(split.train["tenure"].mean())
    encoded = fitted.transform(build_features(split.test))
    assert np.isfinite(encoded).all()


def test_same_rows_encode_the_same_alone_or_in_a_batch(bundle, customers):
    valid = validate(customers).valid
    together = predict_scores(bundle, valid)
    alone = [predict_scores(bundle, valid.loc[[index]])[0] for index in valid.index]
    np.testing.assert_allclose(together, alone)


def test_scores_are_probabilities_and_order_makes_sense(bundle, customers):
    middle, settled, risky = predict_scores(bundle, validate(customers).valid)
    assert 0 < settled < middle < risky < 1


def test_committed_model_matches_reported_test_metrics(bundle, split):
    from churn.evaluate import full_metrics

    scores = predict_scores(bundle, split.test)
    actual = full_metrics(split.test["churn"], scores, bundle.threshold)
    assert actual == pytest.approx(bundle.metadata["test_metrics"], abs=1e-6)


def test_contributions_add_up_to_the_score(bundle, customers):
    valid = validate(customers).valid
    base = reference_score(bundle)
    logit = np.log(base / (1 - base)) + contributions(bundle, valid).sum(axis=1)
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), predict_scores(bundle, valid))


def test_artifact_round_trip_and_tamper_check(tmp_path, split):
    small = split.train.head(200)
    pipeline = make_pipeline(LogisticRegression()).fit(build_features(small), small["churn"])
    model, metadata = tmp_path / "m.skops", tmp_path / "m.json"
    save_bundle(pipeline, {"threshold": 0.4}, model, metadata)
    loaded = load_bundle(model, metadata)
    assert loaded.threshold == 0.4
    np.testing.assert_array_equal(
        predict_scores(loaded, small), pipeline.predict_proba(build_features(small))[:, 1]
    )
    model.write_bytes(model.read_bytes() + b"x")
    with pytest.raises(ArtifactError, match="checksum"):
        load_bundle(model, metadata)
    with pytest.raises(ArtifactError, match="No trained model"):
        load_bundle(tmp_path / "missing.skops", metadata)


def test_artifact_with_unknown_type_is_refused(tmp_path):
    import hashlib
    import json

    import skops.io as sio

    from churn.schema import SchemaError

    model, metadata = tmp_path / "m.skops", tmp_path / "m.json"
    sio.dump({"payload": SchemaError}, model)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    metadata.write_text(json.dumps({"model_sha256": digest, "threshold": 0.5}))
    with pytest.raises(ArtifactError, match="untrusted"):
        load_bundle(model, metadata)


def test_selection_prefers_simplest_within_one_standard_error():
    table = pd.DataFrame(
        {"model": ["simple", "complex"], "complexity_order": [0, 1],
         "cv_average_precision": [0.66, 0.665], "cv_average_precision_se": [0.01, 0.01]}
    )
    assert select_model(table) == "simple"
    table["cv_average_precision_se"] = 0.001
    assert select_model(table) == "complex"


def test_config_is_consistent():
    config = load_config()
    assert config["split"]["test"] + config["split"]["validation"] < 1
    assert 0 < config["risk_bands"]["high_cutoff"] < 1
