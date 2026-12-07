"""Графики для отчёта по результатам пилота.

Строит 4 панели средних значений метрик по условиям 2x2 с error bars
(стандартная ошибка среднего), а также сводный график распределений.
Сохраняет PNG в results/.

Запуск: python plots.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless-режим, без GUI
import matplotlib.pyplot as plt

import config as C

RESULTS = C.RESULTS_DIR


METRIC_LABELS = {
    "ttff": "TTFF, с (П2)",
    "fix_dur_mean": "Средняя длит. фиксаций, с (П3)",
    "entropy": "Энтропия по цветовым AOI, бит (П4)",
    "pupil_raw": "Диаметр зрачка, мм (П5)",
    "nasa_tlx": "NASA-TLX, баллы (П6)",
}


def _agg_with_sem(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Среднее и SEM по условию для одной метрики."""
    g = df.groupby("condition")[metric]
    out = pd.DataFrame({
        "mean": g.mean(),
        "sem": g.std(ddof=1) / np.sqrt(g.count()),
    })
    # фиксированный порядок условий
    out = out.reindex(["X1Y1", "X1Y2", "X2Y1", "X2Y2"])
    return out


def plot_metric_panel(ax, df: pd.DataFrame, metric: str):
    """Одна панель: столбики средних + error bars (SEM)."""
    agg = _agg_with_sem(df, metric)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]  # по условиям
    x = np.arange(len(agg))
    ax.bar(x, agg["mean"].values, yerr=agg["sem"].values,
           color=colors, capsize=4, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_xlabel("Условие - плотность и цвет")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=10)


def plot_four_panels(df: pd.DataFrame):
    """Сводный график 2x2 по метрикам П2–П5."""
    metrics = ["ttff", "fix_dur_mean", "entropy", "pupil_raw"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m in zip(axes.flat, metrics):
        plot_metric_panel(ax, df, m)
    fig.suptitle("Средние метрики по условиям (пилот, mean +- SEM)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    out = RESULTS / "metrics_by_condition.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


def plot_subjective_vs_objective(df: pd.DataFrame):
    """Scatter NASA-TLX vs pupil_raw - иллюстрация для H3."""
    sub = df.dropna(subset=["nasa_tlx", "pupil_raw"])
    if len(sub) < 3:
        print("Недостаточно данных для scatter H3")
        return
    colors = {"X1Y1": "#4C72B0", "X1Y2": "#DD8452",
              "X2Y1": "#55A868", "X2Y2": "#C44E52"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for cond, grp in sub.groupby("condition"):
        ax.scatter(grp["pupil_raw"], grp["nasa_tlx"],
                   color=colors.get(cond, "gray"), label=cond,
                   s=50, alpha=0.8, edgecolor="black", linewidth=0.4)
    # линия тренда
    from scipy import stats
    rho, p = stats.spearmanr(sub["nasa_tlx"], sub["pupil_raw"])
    z = np.polyfit(sub["pupil_raw"], sub["nasa_tlx"], 1)
    xs = np.linspace(sub["pupil_raw"].min(), sub["pupil_raw"].max(), 50)
    ax.plot(xs, np.polyval(z, xs), "k--", linewidth=1.2,
            label=f"тренд (Spearman rho={rho:.2f}, p={p:.3f})")
    ax.set_xlabel(METRIC_LABELS["pupil_raw"])
    ax.set_ylabel(METRIC_LABELS["nasa_tlx"])
    ax.set_title("H3: субъективная vs объективная нагрузка")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS / "h3_subjective_vs_objective.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


def plot_distributions(df: pd.DataFrame):
    """Boxplot-распределения ключевых метрик по условиям."""
    metrics = ["ttff", "entropy", "pupil_raw"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    order = ["X1Y1", "X1Y2", "X2Y1", "X2Y2"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for ax, m in zip(axes, metrics):
        data = [df.loc[df["condition"] == c, m].dropna().values for c in order]
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True,
                        widths=0.6)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(METRIC_LABELS.get(m, m), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Распределения метрик по условиям", fontsize=12)
    fig.tight_layout()
    out = RESULTS / "distributions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


if __name__ == "__main__":
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    print(f"Загружено {len(df)} строк из metrics.csv")
    plot_four_panels(df)
    plot_subjective_vs_objective(df)
    plot_distributions(df)
    print(f"\nВсе графики в: {RESULTS}")
