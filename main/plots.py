"""Графики: сводные панели, распределения, диаграмма
коэффициентов с ДИ, взаимодействие, QQ-график, нелинейность.

Сохраняет PNG в results/.
Запуск: python plots.py
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf

import config as C

RESULTS = C.RESULTS_DIR

METRIC_LABELS = {
    "ttff": "ВПФ, с (П2)",
    "fix_dur_mean": "Средняя длит. фиксаций, с (П3)",
    "entropy": "Энтропия по цветовым ОИ, бит (П4)",
    "pupil_raw": "Диаметр зрачка, мм (П5)",
    "nasa_tlx": "NASA-TLX, баллы (П6)",
}

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
COND_ORDER = ["X1Y1", "X1Y2", "X2Y1", "X2Y2"]
COND_COLORS = dict(zip(COND_ORDER, COLORS))


# Общие вспомогательные
def _add_factor_columns(df):
    out = df.copy()
    out["density_hi"] = (out["density"] == "high").astype(int)
    out["color_hi"] = (out["color_var"] == "high").astype(int)
    return out


def _fit(df, metric):
    sub = _add_factor_columns(df.dropna(subset=[metric]))
    formula = f"{metric} ~ density_hi * color_hi"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = smf.mixedlm(formula, sub, groups=sub["stim_id"])
            return m.fit(reml=True, method="lbfgs"), "ЛМСЭ"
        except Exception:
            r = smf.ols(formula, sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["participant"]})
            return r, "МНК"


def _agg_with_sem(df, metric):
    g = df.groupby("condition")[metric]
    out = pd.DataFrame({
        "mean": g.mean(),
        "sem": g.std(ddof=1) / np.sqrt(g.count()),
    })
    return out.reindex(COND_ORDER)


# 1. Четыре панели средних
def plot_metric_panel(ax, df, metric):
    agg = _agg_with_sem(df, metric)
    x = np.arange(len(agg))
    ax.bar(x, agg["mean"].values, yerr=agg["sem"].values,
           color=COLORS, capsize=4, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_xlabel("Условие: плотность и цвет")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=10)


def plot_four_panels(df):
    metrics = ["ttff", "fix_dur_mean", "entropy", "pupil_raw"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m in zip(axes.flat, metrics):
        plot_metric_panel(ax, df, m)
    fig.suptitle("Средние метрики по условиям (пилот, среднее +- СОС)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    out = RESULTS / "metrics_by_condition.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


# 2. H3: субъективная против объективной
def plot_subjective_vs_objective(df):
    sub = df.dropna(subset=["nasa_tlx", "pupil_raw"])
    if len(sub) < 3:
        print("Недостаточно данных для диаграммы H3")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for cond, grp in sub.groupby("condition"):
        ax.scatter(grp["pupil_raw"], grp["nasa_tlx"],
                   color=COND_COLORS.get(cond, "gray"), label=cond,
                   s=50, alpha=0.8, edgecolor="black", linewidth=0.4)
    rho, p = stats.spearmanr(sub["nasa_tlx"], sub["pupil_raw"])
    z = np.polyfit(sub["pupil_raw"], sub["nasa_tlx"], 1)
    xs = np.linspace(sub["pupil_raw"].min(), sub["pupil_raw"].max(), 50)
    ax.plot(xs, np.polyval(z, xs), "k--", linewidth=1.2,
            label=f"тренд (Спирмен rho={rho:.2f}, p={p:.3f})")
    ax.set_xlabel(METRIC_LABELS["pupil_raw"])
    ax.set_ylabel(METRIC_LABELS["nasa_tlx"])
    ax.set_title("H3: субъективная и объективная нагрузка")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS / "h3_subjective_vs_objective.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


# 3. Распределения
def plot_distributions(df):
    metrics = ["ttff", "entropy", "pupil_raw"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, m in zip(axes, metrics):
        data = [df.loc[df["condition"] == c, m].dropna().values
                for c in COND_ORDER]
        bp = ax.boxplot(data, tick_labels=COND_ORDER,
                        patch_artist=True, widths=0.6)
        for patch, color in zip(bp["boxes"], COLORS):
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


# 4. Коэффициенты с 95% ДИ
def plot_coefficients(df):
    metrics = ["ttff", "entropy", "pupil_raw"]
    labels = {"density_hi": "плотность", "color_hi": "цвет",
              "density_hi:color_hi": "взаимодействие"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, m in zip(axes, metrics):
        res, method = _fit(df, m)
        ci = res.conf_int()
        terms = [t for t in res.params.index if t in labels]
        coefs = [res.params[t] for t in terms]
        lows = [ci.loc[t, 0] for t in terms]
        highs = [ci.loc[t, 1] for t in terms]
        y = np.arange(len(terms))
        ax.errorbar(coefs, y,
                    xerr=[np.array(coefs) - np.array(lows),
                          np.array(highs) - np.array(coefs)],
                    fmt="o", color="#4C72B0", capsize=5, markersize=8)
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([labels[t] for t in terms])
        ax.set_title(f"{METRIC_LABELS.get(m, m)} ({method})", fontsize=10)
        ax.set_xlabel("коэффициент (95% ДИ)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Коэффициенты модели с 95% доверительными интервалами",
                 fontsize=12)
    fig.tight_layout()
    out = RESULTS / "coef_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


# 5. Взаимодействие
def plot_interaction(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, m in zip(axes, ["ttff", "entropy"]):
        sub = df.dropna(subset=[m])
        for color_var, marker, color in [("low", "o", "#4C72B0"),
                                          ("high", "s", "#DD8452")]:
            grp = sub[sub["color_var"] == color_var]
            means = grp.groupby("density")[m].mean()
            sems = grp.groupby("density")[m].sem()
            ax.errorbar([0, 1],
                        means.reindex(["low", "high"]).values,
                        yerr=sems.reindex(["low", "high"]).values,
                        marker=marker, label=f"цвет: {color_var}",
                        color=color, capsize=4, linewidth=1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["низкая", "высокая"])
        ax.set_xlabel("плотность элементов")
        ax.set_ylabel(METRIC_LABELS.get(m, m))
        ax.set_title(f"Взаимодействие для {METRIC_LABELS.get(m, m)}",
                     fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS / "interaction_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


# 6. QQ-график остатков
def plot_qq(df):
    sub = _add_factor_columns(df.dropna(subset=["ttff"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = smf.mixedlm("ttff ~ density_hi * color_hi", sub,
                            groups=sub["stim_id"])
            res = m.fit(reml=True, method="lbfgs")
        except Exception:
            res = smf.ols("ttff ~ density_hi * color_hi", sub).fit()
    resid = res.resid
    fig, ax = plt.subplots(figsize=(5, 5))
    stats.probplot(resid, dist="norm", plot=ax)
    ax.set_title("QQ-график остатков (ВПФ)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS / "qq_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


# 7. Нелинейность диаметра зрачка
def plot_nonlinearity(df):
    sub = df.dropna(subset=["pupil_raw"]).copy()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sub["n_elements"], sub["pupil_raw"], alpha=0.6,
               s=40, color="#4C72B0", edgecolor="black", linewidth=0.4)
    z = np.polyfit(sub["n_elements"], sub["pupil_raw"], 2)
    xs = np.linspace(sub["n_elements"].min(),
                     sub["n_elements"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), "r--", linewidth=1.5,
            label="квадратичная кривая")
    ax.set_xlabel("Число элементов (плотность)")
    ax.set_ylabel("Диаметр зрачка, мм")
    ax.set_title("H2: нелинейность диаметра зрачка от плотности")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS / "nonlinearity_pupil.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out}")


if __name__ == "__main__":
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    print(f"Загружено {len(df)} строк из metrics.csv")
    plot_four_panels(df)
    plot_subjective_vs_objective(df)
    plot_distributions(df)
    plot_coefficients(df)
    plot_interaction(df)
    plot_qq(df)
    plot_nonlinearity(df)
    print(f"\nВсе графики в: {RESULTS}")
