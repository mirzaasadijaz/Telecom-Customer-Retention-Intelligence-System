# Telecom Customer Retention Intelligence System

Ranks telecom customers by how likely they look to leave, so that a retention team can decide whom to contact first. It includes a reproducible training pipeline, a Streamlit dashboard and a command-line scorer.

![Dashboard overview](docs/images/overview.png)

## Results

Measured on 1,409 test customers (374 of whom churned) that were not used to choose the model or the threshold.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC (AP) | False pos. | False neg. |
|---|---|---|---|---|---|---|---|---|---|
| Always predict "stays" | – | 73.5% | 0% | 0% | 0.000 | – | – | 0 | 374 |
| Existing random forest, retrained on the same split | 0.50 | 78.8% | 62.7% | 49.5% | 0.553 | 0.823 | 0.610 | 110 | 189 |
| Logistic regression | 0.50 | 80.5% | 66.3% | 53.7% | 0.594 | 0.848 | 0.666 | 102 | 173 |
| **Logistic regression (selected)** | **0.29** | **75.5%** | **52.6%** | **77.3%** | **0.626** | **0.848** | **0.666** | **260** | **85** |

95% bootstrap intervals for the selected model: recall 72.8% to 81.4%, precision 48.4% to 56.6%, ROC-AUC 0.826 to 0.869.

In plain terms:

- It finds about three in four churners. About half of the customers it flags did churn.
- Accuracy is lower than at threshold 0.50, and only two points above predicting that nobody leaves. That is the price of missing fewer churners.
- Of the 100 highest-scored test customers, 84 had churned. A random 100 would contain about 27.
- Most of the recall gain comes from the threshold. The better model adds a smaller improvement in ranking.

**Why not judge it on accuracy?** Only 27% of customers churn, so a model that never predicts churn is already 73.5% accurate and finds nobody.

### Where the project started

`scripts/reproduce_baseline.py` retrains the first version exactly: 79.8% accuracy, 46.6% recall and 67.2% precision, against a 73.5% baseline. Those numbers come from its original, unstratified split, so compare models using the table above and not across the two.

The first version's `customer_churn_predictions.csv` scored the full dataset, 80% of which the model had been trained on. Its scores looked much better than they were, so the file was removed.

## Business problem

Contacting every customer is expensive, and contacting nobody loses the ones who might have stayed. The model orders customers by risk, and the threshold decides how far down the list to go.

It does not show **why** customers leave or whether an offer would keep them. The dataset has no costs, offers or campaign results, so this project makes no claim about savings.

## Dataset

`data/telco_customer_churn.csv` is the public Telco Customer Churn sample: 7,043 customers, 21 columns, 26.5% churn. It is a teaching dataset, not data from a client.

Checks (full output in `reports/data_quality.json`):

- `total_charges` is blank for 11 customers, all with zero months of tenure.
- No duplicate customer IDs, and no outliers by the 1.5 x IQR rule.
- 18 groups of customers have identical attributes but different outcomes, which limits what any model can achieve.
- 12 test customers share a profile with someone in the development data. They are different customers, so they were kept.

## How it works

```
CSV ─> validation ─> stratified split (60 / 20 / 20, seed 42)
                      ├─ train ─────> 6 models, repeated 5-fold CV ─> simplest within 1 SE of best
                      ├─ validation ─> threshold: highest with recall >= 75%
                      └─ test ──────> scored once, for the report
                                        │
              models/churn_model.skops + metadata.json
                      ├─ app.py              dashboard
                      └─ scripts/predict.py  command line
```

Scaling and encoding are part of the scikit-learn pipeline, so they are fitted on training folds only. Nothing is oversampled; class weighting was tested as a model option.

### Model comparison

Cross-validated on the training split only.

| Model | Average precision | Std. error | ROC-AUC |
|---|---|---|---|
| **Logistic regression** | **0.682** | 0.007 | 0.854 |
| Logistic regression, class-weighted | 0.680 | 0.007 | 0.853 |
| LightGBM | 0.672 | 0.005 | 0.849 |
| Random forest, tuned | 0.672 | 0.005 | 0.850 |
| Histogram gradient boosting | 0.671 | 0.005 | 0.849 |
| Existing random forest | 0.630 | 0.006 | 0.830 |

More complex models did not help on this dataset, so the simplest one is used. `gender` and `total_charges` were dropped because removing them did not hurt (`reports/feature_ablation.csv`).

| ROC | Precision-recall |
|---|---|
| ![ROC curve](reports/figures/roc_curve.png) | ![Precision-recall curve](reports/figures/precision_recall_curve.png) |

| Confusion matrix | What the model relies on |
|---|---|
| ![Confusion matrix](reports/figures/confusion_matrix.png) | ![Feature importance](reports/figures/feature_importance.png) |

### Threshold trade-off

Validation split, 1,409 customers. The full table is `reports/threshold_validation.csv`.

| Threshold | Precision | Recall | F1 | False pos. | False neg. | Flagged |
|---|---|---|---|---|---|---|
| 0.20 | 47.1% | 85.0% | 0.606 | 357 | 56 | 47.9% |
| 0.25 | 49.8% | 78.9% | 0.611 | 297 | 79 | 42.0% |
| **0.29** | **53.7%** | **75.4%** | **0.627** | **243** | **92** | **37.3%** |
| 0.35 | 58.2% | 70.9% | 0.639 | 190 | 109 | 32.3% |
| 0.40 | 61.0% | 65.2% | 0.630 | 156 | 130 | 28.4% |
| 0.50 | 67.1% | 52.9% | 0.592 | 97 | 176 | 20.9% |
| 0.60 | 72.8% | 32.9% | 0.453 | 46 | 251 | 12.0% |

A lower threshold finds more churners and contacts more customers who would have stayed. The 75% target is a working assumption. Choose the point from your own contact cost and customer value.

## Dashboard

| Page | What it does |
|---|---|
| Overview | Main results, and what to expect from contacting the top N |
| Churn analysis | Observed churn by segment, with filters |
| Model performance | Test metrics, curves, threshold explorer, results by customer group |
| Score one customer | Score, risk category and the attributes behind it |
| Prioritize customers | Scores a CSV, ranks it and exports the top 100 or any number |

![Model performance](docs/images/performance.png)
![Score one customer](docs/images/single_customer.png)
![Prioritize customers](docs/images/prioritize.png)

## Installation

Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # requirements.txt alone is enough for the dashboard
streamlit run app.py
```

CSV upload is locked until you either set `upload_password` in `.streamlit/secrets.toml` (copy `secrets.toml.example`) or, on your own machine, start the app with `CHURN_ALLOW_UPLOADS=1`.

## Scoring from the command line

```bash
python scripts/predict.py customers.csv outputs/ranked.csv --top 100
```

The CSV needs the dataset's columns except `gender`, `total_charges` and `churn`; the dashboard offers a template. If any row is invalid, nothing is written unless you pass `--skip-invalid`.

Risk categories: **Low** is below the threshold, **Medium** is from the threshold up to 0.60, and **High** is 0.60 or more.

## Training

```bash
python scripts/reproduce_baseline.py   # the first version's results
python scripts/train.py                # about two minutes on four cores
```

Settings are in `config/config.yaml`. With the pinned packages the metrics are repeatable. Keep scikit-learn at 1.8.0 when reproducing the first version: 1.10, for example, samples class-weighted forests differently and gives other numbers.

`notebooks/churn_analysis.ipynb` walks through the same steps with explanations.

The model is saved with [skops](https://skops.readthedocs.io) instead of pickle, because opening a pickle file can run arbitrary code. The app also checks the file's SHA-256 before loading it.

## SQL tables

`sql_data.sql` loads the CSV into MySQL 8 and splits it into `customers`, `services` and `billing`, linked by customer ID, for use in Power BI or Tableau. The `customer_churn` view joins them again, and its CSV export can be scored with `scripts/predict.py`.

```bash
mysql --local-infile=1 -u <user> -p < sql_data.sql
```

The script drops and rebuilds its own tables in `telco_project_db`. The server must allow local files (`SET GLOBAL local_infile = 1;`).

## Testing

```bash
pytest
ruff check .
```

Tests cover preprocessing, schema validation, inference, thresholds, batch scoring, CSV export, invalid input and every dashboard page. They also check that the SQL script covers every dataset column. They use the saved model and take seconds. GitHub Actions runs them on Python 3.12 and 3.13.

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for Streamlit Community Cloud steps and what to change before using real customer data.

## Limitations

- One undated public snapshot. The model has not been tested on later customers or on a real operator's data.
- The dataset does not say how far ahead churn was measured, so the score has no defined time window.
- Recall is uneven: 86% for month-to-month customers, 19% for one-year contracts and 0 of 9 churners for two-year contracts.
- Senior citizens are flagged twice as often as others (68% against 34%). They also churn more in this data, but review this before acting on it.
- Explanations describe the model, not the causes of churn. Changing an attribute does not guarantee that a customer stays.
- The shared upload password suits a demo, not production access control.

## Repository layout

```
app.py                  Streamlit dashboard
config/config.yaml      seeds, split, threshold rule, limits
data/                   source dataset
docs/                   deployment guide, screenshots
models/                 saved model and metadata
notebooks/              analysis notebook
reports/                metrics, tables and figures written by training
scripts/                train.py, predict.py, reproduce_baseline.py
sql_data.sql            MySQL script: customers, services and billing tables
src/churn/              shared library code
tests/                  test suite
```
