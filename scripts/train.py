"""Train, select and evaluate the churn model, then write artifacts and reports.

Order matters and is fixed:
  1. split; 2. compare models by CV on the training split; 3. pick the
  threshold on the validation split; 4. score the test split once.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import figures  # noqa: E402
from churn.artifacts import ModelBundle, save_bundle  # noqa: E402
from churn.config import load_config, path_for  # noqa: E402
from churn.data import load_clean, load_raw, quality_report, split_data  # noqa: E402
from churn.evaluate import (  # noqa: E402
    bootstrap_intervals,
    calibration_table,
    choose_threshold,
    classification_metrics,
    curve_table,
    full_metrics,
    ranking_table,
    subgroup_table,
    threshold_table,
)
from churn.explain import global_importance, transformed_mean  # noqa: E402
from churn.features import FEATURES, build_features  # noqa: E402
from churn.modeling import (  # noqa: E402
    EXISTING,
    compare_models,
    feature_ablation,
    original_frame,
    select_model,
)
from churn.schema import TARGET  # noqa: E402


def main(n_jobs: int) -> None:
    config = load_config()
    reports = path_for("reports")
    (reports / "figures").mkdir(parents=True, exist_ok=True)

    raw, clean = load_raw(), load_clean()
    split = split_data(clean)
    quality = quality_report(raw, split)

    print("Feature ablation (training split)...")
    ablation = feature_ablation(split.train, raw, config, n_jobs)
    print(ablation.round(4).to_string(index=False))

    print("\nModel comparison (training split)...")
    comparison, fitted = compare_models(split.train, raw, config, n_jobs)
    chosen = select_model(comparison)
    print(comparison.round(4).to_string(index=False))
    print(f"Selected: {chosen}")
    pipeline = fitted[chosen]

    def scores(name, part):
        frame = original_frame(part, raw) if name == EXISTING else build_features(part)
        return fitted[name].predict_proba(frame)[:, 1]

    validation_y = split.validation[TARGET]
    sweep = threshold_table(
        validation_y, scores(chosen, split.validation), config["threshold"]["grid_step"]
    )
    threshold = choose_threshold(sweep, config["threshold"]["target_recall"])
    validation = {
        name: full_metrics(validation_y, scores(name, split.validation), 0.5)
        for name in fitted
    }

    # Everything is fixed from here on. The test split is used for reporting only.
    test_y = split.test[TARGET]
    test_scores = scores(chosen, split.test)
    existing_scores = scores(EXISTING, split.test)
    metrics = {
        "selected_model": chosen,
        "threshold": threshold,
        "threshold_rule": (
            f"highest validation threshold with recall >= {config['threshold']['target_recall']}"
        ),
        "validation_by_model_at_0.5": validation,
        "validation_selected": full_metrics(
            validation_y, scores(chosen, split.validation), threshold
        ),
        "test": {
            "majority_baseline": classification_metrics(test_y, [0] * len(test_y)),
            "existing_model_at_0.5": full_metrics(test_y, existing_scores, 0.5),
            "selected_model_at_0.5": full_metrics(test_y, test_scores, 0.5),
            "selected_model_at_threshold": full_metrics(test_y, test_scores, threshold),
            "ci95_selected_model_at_threshold": bootstrap_intervals(
                test_y, test_scores, threshold, seed=config["seed"]
            ),
            "ci95_difference_vs_existing_model": bootstrap_intervals(
                test_y, test_scores, threshold, seed=config["seed"],
                reference=(existing_scores, 0.5),
            ),
        },
    }

    metadata = {
        "model_name": chosen,
        "settings": comparison.set_index("model").loc[chosen, "best_settings"],
        "threshold": threshold,
        "features": FEATURES,
        "reference_mean": transformed_mean(pipeline, split.train),
        "seed": config["seed"],
        "training_rows": len(split.train),
        "test_metrics": metrics["test"]["selected_model_at_threshold"],
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    save_bundle(pipeline, metadata)

    importance = global_importance(
        ModelBundle(pipeline, metadata), split.validation, validation_y, config["seed"]
    )
    calibration = calibration_table(test_y, test_scores)
    curves = {chosen: test_scores, EXISTING: existing_scores}
    tables = {
        "feature_ablation": ablation,
        "model_comparison": comparison,
        "threshold_validation": sweep,
        "feature_importance": importance,
        "test_ranking": ranking_table(test_y, test_scores),
        "test_calibration": calibration,
        "test_curves": curve_table(test_y, curves),
        "test_subgroups": subgroup_table(
            split.test.assign(gender=raw.loc[split.test.index, "gender"]),
            test_y, test_scores, threshold,
            ["gender", "senior_citizen", "contract", "internet_service"],
        ),
    }
    for name, table in tables.items():
        table.round(6).to_csv(reports / f"{name}.csv", index=False)
    for name, content in (("metrics", metrics), ("data_quality", quality)):
        text = json.dumps(content, indent=2) + "\n"
        (reports / f"{name}.json").write_text(text, encoding="utf-8")

    out = reports / "figures"
    final = metrics["test"]["selected_model_at_threshold"]
    figures.roc_figure(test_y, curves, out / "roc_curve.png")
    figures.pr_figure(
        test_y, curves, (final["recall"], final["precision"], threshold),
        out / "precision_recall_curve.png",
    )
    figures.confusion_figure(
        final, f"Test set at threshold {threshold:.2f}", out / "confusion_matrix.png"
    )
    figures.comparison_figure(comparison, out / "model_comparison.png")
    figures.threshold_figure(sweep, threshold, out / "threshold_tradeoff.png")
    figures.importance_figure(importance, out / "feature_importance.png")
    figures.calibration_figure(calibration, out / "calibration.png")
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel CV workers")
    main(parser.parse_args().n_jobs)
