"""Static report figures. Colors come from a colorblind-checked palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

STYLE = {
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}


def _axes(title: str, xlabel: str, ylabel: str, size=(6.4, 4.6)):
    figure, axes = plt.subplots(figsize=size)
    axes.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axes.grid(True)
    return figure, axes


def _save(figure, path: Path) -> None:
    figure.savefig(path)
    plt.close(figure)


def roc_figure(y, models: dict[str, np.ndarray], path: Path) -> None:
    with plt.rc_context(STYLE):
        figure, axes = _axes("ROC curve, test set", "False positive rate", "Recall")
        for (name, scores), color in zip(models.items(), (BLUE, ORANGE), strict=False):
            fpr, tpr, _ = roc_curve(y, scores)
            axes.plot(fpr, tpr, color=color, label=name)
        axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
                  label="Random ranking")
        axes.legend(loc="lower right")
        _save(figure, path)


def pr_figure(y, models: dict[str, np.ndarray], operating_point, path: Path) -> None:
    with plt.rc_context(STYLE):
        figure, axes = _axes("Precision-recall curve, test set", "Recall", "Precision")
        for (name, scores), color in zip(models.items(), (BLUE, ORANGE), strict=False):
            precision, recall, _ = precision_recall_curve(y, scores)
            axes.plot(recall[:-1], precision[:-1], color=color, label=name)
        rate = float(np.mean(y))
        axes.axhline(rate, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
                     label=f"Contact everyone ({rate:.0%})")
        recall, precision, threshold = operating_point
        axes.plot(recall, precision, "o", color=BLUE, markersize=9, markeredgecolor="white",
                  markeredgewidth=2)
        axes.annotate(f"Threshold {threshold:.2f}", (recall, precision), xytext=(10, 10),
                      textcoords="offset points", color=INK)
        axes.set_ylim(0, 1.02)
        axes.legend(loc="lower left")
        _save(figure, path)


def confusion_figure(metrics: dict, title: str, path: Path) -> None:
    counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(5.4, 4.2))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fe", "#0f4a96"])
        axes.imshow(counts, cmap=cmap, vmin=0, aspect="auto")
        notes = [["Correctly left alone", "Contacted, would have stayed"],
                 ["Missed churners", "Churners flagged"]]
        for row in range(2):
            for column in range(2):
                dark = counts[row, column] > counts.max() * 0.5
                ink = "white" if dark else INK
                axes.text(column, row - 0.06, f"{counts[row, column]:,}", ha="center",
                          va="center", fontsize=18, fontweight="bold", color=ink)
                axes.text(column, row + 0.2, notes[row][column], ha="center", va="center",
                          fontsize=8.5, color=ink)
        axes.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
        axes.set_yticks([0, 1], ["Stayed", "Churned"])
        axes.tick_params(length=0)
        axes.spines[:].set_visible(False)
        axes.set_xticks([0.5], minor=True)
        axes.set_yticks([0.5], minor=True)
        axes.grid(which="minor", color="white", linewidth=2)
        axes.tick_params(which="minor", length=0)
        axes.set_title(title)
        _save(figure, path)


def comparison_figure(comparison: pd.DataFrame, path: Path) -> None:
    table = comparison.sort_values("cv_average_precision")
    with plt.rc_context(STYLE):
        figure, axes = _axes(
            "Model comparison, cross-validated on training data",
            "Average precision (mean and one standard error)", "", (7.6, 3.8))
        axes.errorbar(table["cv_average_precision"], table["model"],
                      xerr=table["cv_average_precision_se"], fmt="o", color=BLUE,
                      markersize=8, elinewidth=2)
        for position, value in enumerate(table["cv_average_precision"]):
            axes.annotate(f"{value:.3f}", (value, position), xytext=(0, 8),
                          textcoords="offset points", ha="center", color=INK, fontsize=9)
        axes.set_ylim(-0.5, len(table) - 0.3)
        axes.grid(axis="y", visible=False)
        _save(figure, path)


def threshold_figure(table: pd.DataFrame, threshold: float, path: Path) -> None:
    with plt.rc_context(STYLE):
        figure, axes = _axes("Threshold trade-off, validation set", "Decision threshold", "")
        shown = table[table["threshold"] <= 0.85]
        for column, label, color in (("recall", "Recall", BLUE), ("precision", "Precision", ORANGE),
                                     ("predicted_churn_rate", "Share of customers flagged", AQUA)):
            axes.plot(shown["threshold"], shown[column], color=color, label=label)
        axes.axvline(threshold, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        axes.annotate(f"Selected {threshold:.2f}", (threshold, 0.03), xytext=(6, 0),
                      textcoords="offset points", color=INK)
        axes.set_ylim(0, 1.02)
        axes.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncols=3)
        _save(figure, path)


def importance_figure(importance: pd.DataFrame, path: Path, top: int = 10) -> None:
    table = importance.head(top).iloc[::-1]
    with plt.rc_context(STYLE):
        figure, axes = _axes("What the model relies on, validation set",
                             "Drop in average precision when the attribute is shuffled", "",
                             (7.2, 4.4))
        axes.barh(table["attribute"], table["permutation_ap_drop"], color=BLUE, height=0.55)
        for position, value in enumerate(table["permutation_ap_drop"]):
            axes.annotate(f"{value:.3f}", (max(value, 0), position), xytext=(5, 0),
                          textcoords="offset points", va="center", color=INK, fontsize=9)
        axes.grid(axis="y", visible=False)
        _save(figure, path)


def calibration_figure(table: pd.DataFrame, path: Path) -> None:
    with plt.rc_context(STYLE):
        figure, axes = _axes("Calibration, test set", "Mean churn score in group",
                             "Observed churn rate")
        axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
                  label="Perfect calibration")
        axes.plot(table["mean_score"], table["observed_rate"], "o-", color=BLUE, markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5, label="Model, ten equal groups")
        axes.set(xlim=(0, 1), ylim=(0, 1))
        axes.legend(loc="upper left")
        _save(figure, path)
