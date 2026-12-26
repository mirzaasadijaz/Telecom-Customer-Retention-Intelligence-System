"""Streamlit dashboard for the churn model. Run with: streamlit run app.py"""

from __future__ import annotations

import hmac
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from churn import charts  # noqa: E402
from churn.artifacts import ArtifactError, load_bundle  # noqa: E402
from churn.config import load_config, path_for  # noqa: E402
from churn.data import load_clean, split_data  # noqa: E402
from churn.explain import contributions, describe_value, reference_score  # noqa: E402
from churn.predict import predict_scores, risk_category, score_batch, to_csv_bytes  # noqa: E402
from churn.schema import (  # noqa: E402
    ADD_ONS,
    CATEGORIES,
    REQUIRED,
    SchemaError,
    read_customer_csv,
    validate,
)

TENURE_BANDS = {
    "0-6 months": (0, 6),
    "7-12 months": (7, 12),
    "13-24 months": (13, 24),
    "25-48 months": (25, 48),
    "49-72 months": (49, 72),
}
SEGMENTS = {
    "Contract": "contract",
    "Tenure": "tenure_band",
    "Internet service": "internet_service",
    "Payment method": "payment_method",
    "Tech support": "tech_support",
    "Online security": "online_security",
    "Senior citizen": "senior",
}

st.set_page_config(
    page_title="Customer retention intelligence", page_icon=":material/insights:", layout="wide"
)
st.html(
    """<style>
    .block-container {max-width: 1240px; padding-top: 3.2rem;}
    [data-testid="stMetric"], [class*="st-key-card-"] {background: #fff;}
    [data-testid="stMetricLabel"] p {color: #666;}
    </style>"""
)


# ---------- data (only repository files are cached, never uploads) ----------
@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_customers() -> pd.DataFrame:
    frame = load_clean()
    upper_edges = [-1, *(high for _, high in TENURE_BANDS.values())]
    frame["tenure_band"] = pd.cut(
        frame["tenure"], upper_edges, labels=list(TENURE_BANDS)
    ).astype(str)
    frame["senior"] = frame["senior_citizen"].map({0: "No", 1: "Yes"})
    return frame


@st.cache_data
def get_report(name: str):
    path = path_for("reports") / name
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path)


@st.cache_data
def get_sample() -> pd.DataFrame:
    """Test-split customers: public data the model was not trained on."""
    return split_data(load_clean()).test.drop(columns="churn")


def percent(label: str):
    """One-decimal percentage column. Pair with `as_percent`."""
    return st.column_config.NumberColumn(label, format="%.1f%%")


def as_percent(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame.assign(**{column: frame[column] * 100 for column in columns})


def plot(figure) -> None:
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def card(title: str, caption: str | None = None, stretch: bool = True):
    slug = "".join(letter if letter.isalnum() else "-" for letter in title.lower())
    # Stretching keeps cards that sit side by side the same height.
    height = "stretch" if stretch else "content"
    box = st.container(border=True, key=f"card-{slug}", height=height)
    box.markdown(f"**{title}**")
    if caption:
        box.caption(caption)
    return box


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    for column, (label, value, note) in zip(st.columns(len(items)), items, strict=True):
        column.metric(label, value, help=note, border=True)


def segment_rates(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    table = frame.groupby(column)["churn"].agg(customers="size", churn_rate="mean")
    if column == "tenure_band":
        table = table.reindex([band for band in TENURE_BANDS if band in table.index])
    else:
        table = table.sort_values("churn_rate", ascending=False)
    return table.rename_axis("segment").reset_index()




# ---------- pages ----------
def overview() -> None:
    customers, metrics = get_customers(), get_report("metrics.json")
    final = metrics["test"]["selected_model_at_threshold"]
    ranking = get_report("test_ranking.csv").set_index("top_n")

    st.title("Customer retention intelligence")
    st.write("Which customers look most likely to leave, and how far to trust that ranking.")
    metric_row(
        [
            ("Customers in dataset", f"{len(customers):,}", "Public Telco sample dataset."),
            ("Observed churn rate", f"{customers['churn'].mean():.1%}", None),
            (
                "Churners found",
                f"{final['recall']:.0%}",
                f"Recall on {final['tp'] + final['fn']} churners in the untouched test set, "
                f"at the validated threshold {final['threshold']:.2f}.",
            ),
            (
                "Flags that were right",
                f"{final['precision']:.0%}",
                "Precision on the test set at the validated threshold.",
            ),
        ]
    )
    left, right = st.columns(2)
    overall = customers["churn"].mean()
    with left, card("Churn rate by contract"):
        plot(charts.churn_rate_bars(segment_rates(customers, "contract"), overall))
    with right, card("Churn rate by tenure"):
        plot(charts.churn_rate_bars(segment_rates(customers, "tenure_band"), overall))

    top = ranking.loc[100]
    with card("If the team can only contact 100 customers"):
        st.write(
            f"In the test set, {top['churners_found']:.0f} of the 100 highest-scored customers "
            f"had churned. A random 100 would contain about {100 * final_rate(final):.0f}. "
            "That is ranking quality on historical data. It does not show how many customers "
            "an offer would keep."
        )
        st.dataframe(
            as_percent(ranking.reset_index(), ["precision", "share_of_all_churners"]),
            hide_index=True,
            column_config={
                "top_n": "Customers contacted",
                "churners_found": "Churners among them",
                "precision": percent("Share who churned"),
                "share_of_all_churners": percent("Share of all churners"),
                "lift": st.column_config.NumberColumn("Times better than random", format="%.1f"),
            },
        )


def final_rate(metrics: dict) -> float:
    total = metrics["tp"] + metrics["fn"] + metrics["tn"] + metrics["fp"]
    return (metrics["tp"] + metrics["fn"]) / total


def analysis() -> None:
    st.title("Customer churn analysis")
    st.write("Observed churn in the historical dataset. These are associations, not causes.")
    customers = get_customers()
    filters = st.columns(3)
    for column, (label, field) in zip(
        filters,
        (("Contract", "contract"), ("Internet service", "internet_service"),
         ("Senior citizen", "senior")),
        strict=True,
    ):
        picked = column.multiselect(label, sorted(get_customers()[field].unique()),
                                    placeholder="All")
        if picked:
            customers = customers[customers[field].isin(picked)]
    if customers.empty:
        st.info("No customers match these filters.")
        return

    rate = customers["churn"].mean()
    metric_row(
        [
            ("Customers selected", f"{len(customers):,}", None),
            ("Churn rate", f"{rate:.1%}", None),
            ("Median tenure", f"{customers['tenure'].median():.0f} months", None),
            ("Median monthly charge", f"${customers['monthly_charges'].median():.2f}", None),
        ]
    )
    left, right = st.columns(2)
    with left, card("Churn rate by segment"):
        choice = st.selectbox("Split by", list(SEGMENTS), label_visibility="collapsed")
        table = segment_rates(customers, SEGMENTS[choice])
        plot(charts.churn_rate_bars(table, rate))
    with right, card("Tenure and contract together", "Blank cells have no customers."):
        cells = customers.pivot_table(
            index="contract", columns="tenure_band", values="churn", aggfunc=["mean", "size"]
        )
        bands = [band for band in TENURE_BANDS if band in cells["mean"].columns]
        plot(charts.churn_heatmap(cells["mean"][bands], cells["size"][bands].fillna(0)))
    with st.expander("Table view"):
        st.dataframe(
            as_percent(table, ["churn_rate"]), hide_index=True,
            column_config={"segment": choice, "customers": "Customers",
                           "churn_rate": percent("Churn rate")},
        )


def performance() -> None:
    metrics = get_report("metrics.json")
    test = metrics["test"]
    final = test["selected_model_at_threshold"]
    threshold = st.session_state["threshold"]
    st.title("Model performance")
    st.write(
        f"Results on {final['tn'] + final['fp'] + final['fn'] + final['tp']:,} test customers "
        "that played no part in choosing the model or the threshold."
    )
    interval = test["ci95_selected_model_at_threshold"]
    metric_row(
        [
            (label, f"{final[key]:.1%}" if key not in ("roc_auc", "average_precision")
             else f"{final[key]:.3f}",
             f"95% interval {interval[key][0]:.3f} to {interval[key][1]:.3f}")
            for label, key in (("Recall", "recall"), ("Precision", "precision"), ("F1", "f1"),
                               ("Accuracy", "accuracy"), ("ROC-AUC", "roc_auc"),
                               ("PR-AUC (AP)", "average_precision"))
        ]
    )
    results, tuning, detail = st.tabs(["Test results", "Threshold trade-off", "Model details"])

    with results:
        names = {
            "majority_baseline": "Always predict stay",
            "existing_model_at_0.5": "Existing random forest, 0.50",
            "selected_model_at_0.5": f"{metrics['selected_model']}, 0.50",
            "selected_model_at_threshold":
                f"{metrics['selected_model']}, {final['threshold']:.2f}",
        }
        columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
                   "fp", "fn", "predicted_churn_rate"]
        shares = ["accuracy", "precision", "recall", "predicted_churn_rate"]
        table = pd.DataFrame({label: test[key] for key, label in names.items()}).T
        with card("Accuracy alone hides the problem",
                  f"Predicting that nobody leaves is already "
                  f"{test['majority_baseline']['accuracy']:.1%} accurate and finds no churners. "
                  "Each model is followed by its decision threshold."):
            st.dataframe(
                as_percent(table[columns].astype(float), shares)
                .rename_axis("Model").reset_index(),
                hide_index=True,
                column_config={
                    "accuracy": percent("Accuracy"),
                    "precision": percent("Precision"),
                    "recall": percent("Recall"),
                    "predicted_churn_rate": percent("Flagged"),
                    **{key: st.column_config.NumberColumn(label, format="%.3f")
                       for key, label in (("f1", "F1"), ("roc_auc", "ROC-AUC"),
                                          ("average_precision", "PR-AUC"))},
                    "fp": st.column_config.NumberColumn("False pos.", format="%d"),
                    "fn": st.column_config.NumberColumn("False neg.", format="%d"),
                },
            )
        curves = get_report("test_curves.csv")
        left, right = st.columns(2)
        with left, card("ROC curve"):
            plot(charts.curve_chart(curves, "roc", final_rate(final)))
        with right, card("Precision-recall curve"):
            plot(charts.curve_chart(curves, "pr", final_rate(final),
                                    (final["recall"], final["precision"])))
        left, right = st.columns(2)
        with left, card(f"Confusion matrix at {final['threshold']:.2f}"):
            plot(charts.confusion_chart(final))
        with right, card("Calibration", "Do scores match observed churn rates?"):
            plot(charts.calibration_chart(get_report("test_calibration.csv")))

    with tuning:
        sweep = get_report("threshold_validation.csv")
        row = sweep.iloc[(sweep["threshold"] - threshold).abs().argmin()]
        with card("What the sidebar threshold does",
                  "Validation customers, so that exploring here never touches the test set."):
            metric_row(
                [
                    ("Recall", f"{row['recall']:.0%}", None),
                    ("Precision", f"{row['precision']:.0%}", None),
                    ("Customers flagged", f"{row['predicted_churn_rate']:.0%}", None),
                    ("False positives", f"{row['fp']:.0f}", "Contacted, but would have stayed."),
                    ("False negatives", f"{row['fn']:.0f}", "Churners nobody contacted."),
                ]
            )
            plot(charts.threshold_chart(sweep, threshold))
            st.write(
                "A lower threshold finds more churners and spends more contacts on customers who "
                "would have stayed. The right point depends on what a contact costs and what a "
                "lost customer costs, which this dataset does not contain."
            )
        with st.expander("Table view"):
            st.dataframe(sweep, hide_index=True)

    with detail:
        with card("Model comparison", "Training data only. The simplest model within one "
                  "standard error of the best is selected."):
            plot(charts.model_comparison_chart(get_report("model_comparison.csv")))
        with card("What the model relies on", "Validation data. A high value means the model uses "
                  "the attribute, not that changing it would keep a customer."):
            plot(charts.importance_chart(get_report("feature_importance.csv")))
        with card("Results by customer group", "Test data at the validated threshold. Recall is "
                  "low where churn is rare, such as one- and two-year contracts."):
            groups = get_report("test_subgroups.csv")
            groups["group"] = groups["group"].str.replace("_", " ").str.capitalize()
            senior = groups["group"] == "Senior citizen"
            groups.loc[senior, "value"] = groups.loc[senior, "value"].map(
                {"0": "No", "1": "Yes"})
            rates = ["churn_rate", "recall", "precision", "predicted_churn_rate"]
            st.dataframe(
                as_percent(groups[["group", "value", "customers", *rates]], rates),
                hide_index=True,
                column_config={"group": "Group", "value": "Value", "customers": "Customers",
                               "churn_rate": percent("Churn rate"), "recall": percent("Recall"),
                               "precision": percent("Precision"),
                               "predicted_churn_rate": percent("Flagged")},
            )


def single_customer() -> None:
    bundle, threshold = get_bundle(), st.session_state["threshold"]
    st.title("Score one customer")
    st.write("Nothing entered here is stored.")
    form, result = st.columns([1, 1], gap="large")
    with form:
        with card("Account", stretch=False):
            a, b = st.columns(2)
            record: dict = {
                "tenure": a.number_input("Tenure (months)", 0, 72, 12),
                "monthly_charges": b.number_input("Monthly charges ($)", 18.0, 120.0, 70.0),
                "contract": a.selectbox("Contract", CATEGORIES["contract"]),
                "payment_method": b.selectbox(
                    "Payment method", CATEGORIES["payment_method"], index=2),
                "paperless_billing": "Yes" if a.toggle("Paperless billing", True) else "No",
                "senior_citizen": int(b.toggle("Senior citizen")),
                "partner": "Yes" if a.toggle("Has a partner") else "No",
                "dependents": "Yes" if b.toggle("Has dependents") else "No",
            }
        with card("Services", stretch=False):
            a, b = st.columns(2)
            record["internet_service"] = a.selectbox(
                "Internet service", CATEGORIES["internet_service"], index=1)
            phone = b.toggle("Phone service", True)
            record["phone_service"] = "Yes" if phone else "No"
            lines = b.toggle("Multiple lines", disabled=not phone)
            record["multiple_lines"] = "Yes" if lines and phone else "No"
            online = record["internet_service"] != "No"
            for index, name in enumerate(ADD_ONS):
                label = name.replace("_", " ").capitalize().replace("tv", "TV")
                chosen = (a, b)[index % 2].toggle(label, disabled=not online)
                record[name] = "Yes" if chosen and online else "No"

    customer = validate(pd.DataFrame([record]), require_id=False).valid
    score = float(predict_scores(bundle, customer)[0])
    band = str(risk_category([score], threshold)[0])
    with result:
        with card("Churn score"):
            a, b = st.columns(2)
            a.metric("Score", f"{score:.0%}")
            b.metric("Risk category", band)
            st.progress(score)
            if score >= threshold:
                st.warning(f"At or above the {threshold:.2f} threshold: worth a retention check.",
                           icon=":material/flag:")
            else:
                st.info(f"Below the {threshold:.2f} threshold: not flagged. Some customers in "
                        "this range still leave.", icon=":material/info:")
            st.caption(
                "The score is an estimate from historical patterns, not a statement about what "
                "this customer will do."
            )
        with card("Why this score", f"Compared with an average training customer "
                  f"({reference_score(bundle):.0%}). Six largest contributions."):
            values = contributions(bundle, customer).iloc[0]
            top = values.reindex(values.abs().sort_values(ascending=False).index)
            table = pd.DataFrame(
                {"label": [f"{name}: {describe_value(customer.iloc[0], name)}"
                           for name in top.index], "contribution": top.to_numpy()}
            )
            plot(charts.contribution_chart(table.head(6)))
            with st.expander("All contributions"):
                st.dataframe(table, hide_index=True, column_config={
                    "label": "Attribute",
                    "contribution": st.column_config.NumberColumn("Log-odds", format="%+.3f")})
            st.caption(
                "These show how the model reached its score. They do not show what causes churn, "
                "and changing one of them does not guarantee that a customer stays."
            )


def uploads_allowed() -> bool:
    """Uploads stay locked until the owner sets a password or opts in locally."""
    if st.session_state.get("upload_ok") or os.environ.get("CHURN_ALLOW_UPLOADS") == "1":
        return True
    try:
        password = str(st.secrets.get("upload_password", ""))
    except StreamlitSecretNotFoundError:
        password = ""
    if not password:
        st.info(
            "Uploads are locked because no upload password is set. The README explains how to "
            "set one. You can still try the sample customers.", icon=":material/lock:")
        return False
    with st.form("login", clear_on_submit=True):
        attempt = st.text_input("Upload password", type="password")
        if st.form_submit_button("Unlock uploads"):
            if hmac.compare_digest(attempt.encode(), password.encode()):
                st.session_state["upload_ok"] = True
                st.rerun()
            time.sleep(1)
            st.error("That password is not correct.")
    return False


def batch() -> None:
    config, threshold = load_config()["batch"], st.session_state["threshold"]
    st.title("Prioritize customers")
    st.write("Score a customer list and export the highest-risk customers for follow-up.")
    source = st.segmented_control("Customers", ["Sample customers", "Upload a CSV"],
                                  default="Sample customers", label_visibility="collapsed")
    if source == "Upload a CSV":
        if not uploads_allowed():
            return
        st.caption(
            f"Up to {config['max_rows']:,} rows. The file is held in memory for this session and "
            "is not written to disk, cached or logged. Remove it with the x beside its name."
        )
        template = get_sample()[["customer_id", *REQUIRED]].head(3)
        st.download_button("Download a template", to_csv_bytes(template), "customer_template.csv",
                           "text/csv", icon=":material/download:")
        upload = st.file_uploader("Customer CSV", type="csv")
        if upload is None:
            return
        try:
            frame = read_customer_csv(upload)
            result = score_batch(get_bundle(), frame, threshold)
        except SchemaError as error:
            st.error(str(error), icon=":material/error:")
            return
    else:
        frame = get_sample()
        st.caption("Test-set customers from the public dataset. The model was not trained on them.")
        result = score_batch(get_bundle(), frame, threshold)

    issues, ranked = result.validation.issues, result.ranked
    if len(issues):
        st.warning(
            f"{result.validation.n_rejected:,} of {len(frame):,} rows were not scored because "
            "they failed validation.", icon=":material/warning:")
        with st.expander("Rows to fix"):
            st.dataframe(issues, hide_index=True)
    for warning in result.validation.warnings:
        st.warning(warning, icon=":material/warning:")
    if ranked.empty:
        return

    counts = ranked["risk_category"].value_counts()
    high_cutoff = max(threshold, load_config()["risk_bands"]["high_cutoff"])
    metric_row(
        [
            ("Customers scored", f"{len(ranked):,}", None),
            ("Flagged", f"{ranked['flagged_for_outreach'].sum():,}",
             f"Score at or above {threshold:.2f}."),
            ("High risk", f"{counts.get('High', 0):,}",
             f"Score at or above {high_cutoff:.2f}."),
            ("Average score", f"{ranked['churn_score'].mean():.0%}", None),
        ]
    )
    with card("Score distribution"):
        plot(charts.score_histogram(ranked["churn_score"], threshold))
    with card("Retention priority", "Highest score first. Scores are estimates."):
        a, b, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
        top_n = a.number_input("Customers to export", 1, len(ranked),
                               min(config["default_top_n"], len(ranked)))
        b.download_button(f"Export top {top_n:,}", to_csv_bytes(ranked, top_n),
                          f"retention_top_{top_n}.csv", "text/csv", type="primary",
                          icon=":material/download:", on_click="ignore")
        shown = ranked.head(top_n).copy()
        shown["risk_category"] = shown["risk_category"].map(
            {"High": "● High", "Medium": "◐ Medium", "Low": "○ Low"})
        st.dataframe(
            shown, hide_index=True, height=420,
            column_config={
                "retention_priority": "Priority",
                "customer_id": "Customer ID",
                "churn_score": st.column_config.ProgressColumn(
                    "Churn score", format="%.2f", min_value=0, max_value=1),
                "risk_category": "Risk",
                "flagged_for_outreach": "Flagged",
                "contract": "Contract",
                "tenure": "Tenure (months)",
                "monthly_charges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
            },
        )


# ---------- shell ----------
try:
    validated = get_bundle().threshold
except ArtifactError as problem:
    st.error(str(problem))
    st.stop()


def reset_threshold() -> None:
    st.session_state["threshold"] = validated


page = st.navigation(
    [
        st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
        st.Page(analysis, title="Churn analysis", icon=":material/groups:"),
        st.Page(performance, title="Model performance", icon=":material/monitoring:"),
        st.Page(single_customer, title="Score one customer", icon=":material/person_search:"),
        st.Page(batch, title="Prioritize customers", icon=":material/format_list_numbered:"),
    ]
)
st.session_state.setdefault("threshold", validated)
with st.sidebar:
    st.slider("Decision threshold", 0.05, 0.95, step=0.01, key="threshold",
              help="Customers scoring at or above this are flagged.")
    st.button("Reset to validated value", on_click=reset_threshold,
              disabled=st.session_state["threshold"] == validated)
    st.caption(
        f"Validated value: {validated:.2f}. It was chosen on validation data to find about 75% of "
        "churners. Other values are for exploration."
    )
page.run()
