"""Interactive Plotly charts for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = "6px,4px"
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def _figure(height: int, **layout) -> go.Figure:
    figure = go.Figure()
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False,
            "tickfont": {"color": MUTED}, "title": {"font": {"color": MUTED}}}
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 36, "b": 8},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": 'system-ui, -apple-system, "Segoe UI", sans-serif', "color": INK},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        xaxis=axis,
        yaxis=axis,
        barcornerradius=4,
    )
    figure.update_xaxes(automargin=True)
    figure.update_yaxes(automargin=True)
    figure.update_layout(**layout)
    return figure


def churn_rate_bars(table: pd.DataFrame, overall: float) -> go.Figure:
    """Horizontal bars. `table` has columns segment, customers, churn_rate."""
    figure = _figure(90 + 44 * len(table))
    figure.add_bar(
        x=table["churn_rate"], y=table["segment"], orientation="h", marker_color=BLUE, width=0.5,
        customdata=table["customers"], text=table["churn_rate"], texttemplate="%{text:.0%}",
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Churn rate %{x:.1%}<br>%{customdata:,} customers<extra></extra>",
    )
    figure.add_vline(x=overall, line={"color": MUTED, "width": 1.5, "dash": DASH},
                     layer="below", annotation_text=f"Average {overall:.0%}",
                     annotation_position="top", annotation_font_color=MUTED)
    figure.update_xaxes(tickformat=".0%", range=[0, max(0.1, table["churn_rate"].max() * 1.18)])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def churn_heatmap(rates: pd.DataFrame, counts: pd.DataFrame) -> go.Figure:
    figure = _figure(300)
    top = max(float(np.nanmax(rates.to_numpy())), 0.01)
    bands = [str(band).removesuffix(" months") for band in rates.columns]
    figure.add_heatmap(
        z=rates, x=bands, y=rates.index, customdata=counts, zmin=0, zmax=top,
        colorscale=SEQUENTIAL, xgap=2, ygap=2, hoverongaps=False,
        colorbar={"tickformat": ".0%", "title": "Churn rate", "thickness": 12},
        hovertemplate="%{y}, %{x} months<br>Churn rate %{z:.1%}<br>%{customdata:,} customers"
                      "<extra></extra>",
    )
    for row, label in enumerate(rates.index):
        for column, band in enumerate(bands):
            value = rates.iat[row, column]
            if pd.notna(value):
                figure.add_annotation(
                    x=band, y=label, text=f"{value:.0%}", showarrow=False,
                    font={"color": "#ffffff" if value > top * 0.45 else INK})
    figure.update_xaxes(showgrid=False, title="Tenure (months)")
    figure.update_yaxes(showgrid=False, autorange="reversed")
    return figure


def curve_chart(curves: pd.DataFrame, kind: str, base_rate: float, point=None) -> go.Figure:
    figure = _figure(380)
    table = curves[curves["curve"] == kind]
    labels = ("False positive rate", "Recall") if kind == "roc" else ("Recall", "Precision")
    for name, color in zip(table["model"].unique(), (BLUE, ORANGE), strict=False):
        part = table[table["model"] == name]
        figure.add_scatter(
            x=part["x"], y=part["y"], mode="lines", name=name, line={"color": color, "width": 2},
            hovertemplate=f"{labels[0]} %{{x:.1%}}<br>{labels[1]} %{{y:.1%}}<extra>{name}</extra>")
    reference = ([0, 1], [0, 1], "Random ranking") if kind == "roc" else (
        [0, 1], [base_rate, base_rate], f"Contact everyone ({base_rate:.0%})")
    figure.add_scatter(x=reference[0], y=reference[1], mode="lines", name=reference[2],
                       line={"color": MUTED, "width": 1.5, "dash": DASH}, hoverinfo="skip")
    if point:
        figure.add_scatter(
            x=[point[0]], y=[point[1]], mode="markers", name="Validated threshold",
            marker={"size": 11, "color": BLUE, "line": {"color": "#ffffff", "width": 2}},
            hovertemplate="Recall %{x:.1%}<br>Precision %{y:.1%}<extra>Validated threshold</extra>")
    figure.update_xaxes(title=labels[0], tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title=labels[1], tickformat=".0%", range=[0, 1.02])
    return figure


def confusion_chart(metrics: dict) -> go.Figure:
    counts = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    notes = [["Correctly left alone", "Flagged, but stayed"], ["Missed churners", "Churners found"]]
    columns, rows = ["Flagged: no", "Flagged: yes"], ["Stayed", "Churned"]
    figure = _figure(320)
    figure.add_heatmap(z=counts, x=columns, y=rows, colorscale=SEQUENTIAL, zmin=0, showscale=False,
                       xgap=2, ygap=2, customdata=notes,
                       hovertemplate="%{customdata}<br>%{z:,} customers<extra></extra>")
    top = max(max(row) for row in counts)
    for r in range(2):
        for c in range(2):
            figure.add_annotation(
                x=columns[c], y=rows[r], showarrow=False,
                text=f"<b style='font-size:22px'>{counts[r][c]:,}</b><br>{notes[r][c]}",
                font={"color": "#ffffff" if counts[r][c] > top * 0.45 else INK})
    figure.update_xaxes(showgrid=False, side="top")
    figure.update_yaxes(showgrid=False, autorange="reversed")
    return figure


def model_comparison_chart(table: pd.DataFrame) -> go.Figure:
    table = table.sort_values("cv_average_precision")
    figure = _figure(320)
    figure.add_scatter(
        x=table["cv_average_precision"], y=table["model"], mode="markers+text",
        marker={"size": 10, "color": BLUE},
        error_x={"type": "data", "array": table["cv_average_precision_se"], "color": BLUE,
                 "thickness": 2, "width": 0},
        text=table["cv_average_precision"].map("{:.3f}".format), textposition="top center",
        hovertemplate="%{y}<br>Average precision %{x:.3f}<extra></extra>")
    figure.update_xaxes(title="Cross-validated average precision, with one standard error")
    figure.update_yaxes(showgrid=False, range=[-0.6, len(table) - 0.3])
    return figure


def threshold_chart(sweep: pd.DataFrame, current: float) -> go.Figure:
    figure = _figure(380, hovermode="x unified")
    for column, name, color in (("recall", "Recall", BLUE), ("precision", "Precision", ORANGE),
                                ("predicted_churn_rate", "Customers flagged", AQUA)):
        figure.add_scatter(x=sweep["threshold"], y=sweep[column], mode="lines", name=name,
                           line={"color": color, "width": 2}, hovertemplate="%{y:.1%}")
    figure.add_vline(x=current, line={"color": MUTED, "width": 1.5, "dash": DASH},
                     annotation_text=f"Current {current:.2f}", annotation_position="bottom right",
                     annotation_font_color=INK)
    figure.update_xaxes(title="Decision threshold", range=[0.01, 0.85], tickformat=".2f")
    figure.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return figure


def calibration_chart(table: pd.DataFrame) -> go.Figure:
    figure = _figure(360)
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                       line={"color": MUTED, "width": 1.5, "dash": DASH}, hoverinfo="skip")
    figure.add_scatter(
        x=table["mean_score"], y=table["observed_rate"], mode="lines+markers",
        name="Model, ten equal groups", line={"color": BLUE, "width": 2},
        marker={"size": 9, "line": {"color": "#ffffff", "width": 2}},
        customdata=table["customers"],
        hovertemplate="Mean score %{x:.1%}<br>Observed churn %{y:.1%}<br>%{customdata} customers"
                      "<extra></extra>")
    figure.update_xaxes(title="Mean churn score", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title="Observed churn rate", tickformat=".0%", range=[0, 1])
    return figure


def importance_chart(table: pd.DataFrame, top: int = 10) -> go.Figure:
    table = table.head(top)
    figure = _figure(90 + 32 * len(table))
    figure.add_bar(
        x=table["permutation_ap_drop"], y=table["attribute"], orientation="h", marker_color=BLUE,
        width=0.55, text=table["permutation_ap_drop"], texttemplate="%{text:.3f}",
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Average precision drops by %{x:.3f}<extra></extra>")
    figure.update_xaxes(title="Drop in average precision when shuffled",
                        range=[0, table["permutation_ap_drop"].max() * 1.15])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def contribution_chart(table: pd.DataFrame) -> go.Figure:
    """`table` has columns label and contribution, strongest first."""
    figure = _figure(110 + 36 * len(table))
    for mask, name, color in ((table["contribution"] >= 0, "Raises the score", RED),
                              (table["contribution"] < 0, "Lowers the score", BLUE)):
        part = table[mask]
        figure.add_bar(x=part["contribution"], y=part["label"], orientation="h", name=name,
                       marker_color=color, width=0.55, text=part["contribution"],
                       texttemplate="%{text:+.2f}", textposition="outside", cliponaxis=False,
                       hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>")
    limit = max(table["contribution"].abs().max() * 1.7, 0.1)
    figure.add_vline(x=0, line={"color": AXIS, "width": 1})
    figure.update_xaxes(title="Log-odds", range=[-limit, limit])
    figure.update_yaxes(autorange="reversed", showgrid=False, categoryorder="array",
                        categoryarray=table["label"].tolist())
    return figure


def score_histogram(scores: pd.Series, threshold: float) -> go.Figure:
    counts, edges = np.histogram(scores, bins=np.linspace(0, 1, 21))
    figure = _figure(280, bargap=0.08)
    figure.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, marker_color=BLUE,
                   customdata=np.column_stack([edges[:-1], edges[1:]]),
                   hovertemplate="Score %{customdata[0]:.0%} to %{customdata[1]:.0%}"
                                 "<br>%{y:,} customers<extra></extra>")
    figure.add_vline(x=threshold, line={"color": MUTED, "width": 1.5, "dash": DASH},
                     annotation_text=f"Threshold {threshold:.2f}", annotation_font_color=INK)
    figure.update_xaxes(title="Churn score", tickformat=".0%", range=[0, 1], showgrid=False)
    figure.update_yaxes(title="Customers")
    return figure
