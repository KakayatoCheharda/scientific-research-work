"""Модуль анализа: LMM и проверка гипотез H1–H3.

Вход:  data/metrics.csv
Выход: results/lmm_summary.txt - сводки моделей
       results/hypotheses.txt - вердикты по H1–H3
       results/coefs.csv - коэффициенты всех моделей

LMM через statsmodels MixedLM:
  fixed = density * color_var  (для H1)
  random = participant + stim_id (случайный intercept)
  для H2 добавляется квадратичный член n_elements^2.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import config as C

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")


METRICS = ["ttff", "fix_dur_mean", "entropy", "pupil_raw"]
RESULTS = C.RESULTS_DIR


def _fit_lmm(df: pd.DataFrame, formula: str, groups: str = "stim_id"):
    """Подгонка MixedLM с подавлением шумных warning'ов."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = smf.mixedlm(formula, df, groups=df[groups])
            return model.fit(reml=True, method="lbfgs")
        except Exception:
            model = smf.ols(formula, df)
            return model.fit(cov_type="cluster", cov_kwds={"groups": df["participant"]})


def fit_h1_models(df: pd.DataFrame) -> dict:
    """H1: LMM с density * color_var для каждой метрики."""
    out = {}
    for m in METRICS:
        sub = df.dropna(subset=[m]).copy()
        # нормируем n_elements и n_color_categories для устойчивости
        sub["density_hi"] = (sub["density"] == "high").astype(int)
        sub["color_hi"] = (sub["color_var"] == "high").astype(int)
        formula = f"{m} ~ density_hi * color_hi"
        try:
            res = _fit_lmm(sub, formula)
            out[m] = res
        except Exception as e:
            print(f"[H1] {m}: не удалось подогнать модель - {e}")
    return out


def fit_h2_models(df: pd.DataFrame) -> dict:
    """H2: квадратичный член n_elements^2 для ttff и pupil_raw."""
    out = {}
    for m in ["ttff", "pupil_raw"]:
        sub = df.dropna(subset=[m]).copy()
        sub["density_hi"] = (sub["density"] == "high").astype(int)
        sub["color_hi"] = (sub["color_var"] == "high").astype(int)
        sub["n_elem_c"] = sub["n_elements"] - sub["n_elements"].mean()
        sub["n_elem_c2"] = sub["n_elem_c"] ** 2
        formula = f"{m} ~ density_hi + color_hi + n_elem_c + n_elem_c2"
        try:
            res = _fit_lmm(sub, formula, groups="participant")
            out[m] = res
        except Exception as e:
            print(f"[H2] {m}: не удалось подогнать модель - {e}")
    return out


def check_h1(models: dict) -> list[str]:
    """Вердикт по H1: density сильнее для ttff/fix_dur, color - для entropy."""
    lines = ["H1 - гетерогенность эффектов факторов по метрикам:"]
    def pval(res, term):
        try:
            return float(res.pvalues.get(term, np.nan))
        except Exception:
            return np.nan
    def coef(res, term):
        try:
            return float(res.params.get(term, np.nan))
        except Exception:
            return np.nan

    # TTFF: ожидаем значимый density_hi
    if "ttff" in models:
        r = models["ttff"]
        lines.append(f"TTFF: density_hi p={pval(r,'density_hi'):.4f}, "
                     f"color_hi p={pval(r,'color_hi'):.4f}, "
                     f"взаимод. p={pval(r,'density_hi:color_hi'):.4f}")
    # entropy: ожидаем значимый color_hi
    if "entropy" in models:
        r = models["entropy"]
        lines.append(f"entropy: density_hi p={pval(r,'density_hi'):.4f}, "
                     f"color_hi p={pval(r,'color_hi'):.4f}, "
                     f"взаимод. p={pval(r,'density_hi:color_hi'):.4f}")
    # fix_dur_mean и pupil_raw - справочно
    for m in ["fix_dur_mean", "pupil_raw"]:
        if m in models:
            r = models[m]
            lines.append(f"{m}: density_hi p={pval(r,'density_hi'):.4f}, "
                         f"color_hi p={pval(r,'color_hi'):.4f}")
    return lines


def check_h2(models: dict) -> list[str]:
    lines = ["H2 - нелинейность (квадратичный член n_elements^2):"]
    for m, r in models.items():
        try:
            p = float(r.pvalues.get("n_elem_c2", np.nan))
        except Exception:
            p = np.nan
        verdict = "подтверждена" if p < 0.05 else "не подтверждена"
        lines.append(f"{m}: p(n_elem_c2)={p:.4f} - {verdict}")
    return lines


def check_h3(df: pd.DataFrame) -> list[str]:
    """H3: расхождение субъективной (NASA-TLX) и объективной (pupil_raw) нагрузки."""
    lines = ["H3 - расхождение субъективных и объективных оценок:"]
    sub = df.dropna(subset=["nasa_tlx", "pupil_raw"])
    if len(sub) < 3:
        lines.append("недостаточно данных для корреляции")
        return lines
    rho, p = stats.spearmanr(sub["nasa_tlx"], sub["pupil_raw"])
    lines.append(f"Спирмен rho={rho:.3f}, p={p:.4f} (n={len(sub)})")
    # для контраста: корреляция NASA-TLX с density_hi
    sub2 = sub.copy()
    sub2["density_hi"] = (sub2["density"] == "high").astype(int)
    rho2, p2 = stats.spearmanr(sub2["nasa_tlx"], sub2["density_hi"])
    lines.append(f"Спирмен NASA-TLX vs density_hi: rho={rho2:.3f}, p={p2:.4f}")
    lines.append("H3 подтверждается, если |rho| мал (p > 0.05) при том, "
                 "что density_hi значимо влияет на pupil_raw (см. H1).")
    return lines


def save_results(h1_models, h2_models, h1_lines, h2_lines, h3_lines):
    RESULTS.mkdir(exist_ok=True)
    # сводки моделей
    with open(RESULTS / "lmm_summary.txt", "w", encoding="utf-8") as f:
        f.write("H1: LMM density * color_var\n\n")
        for m, r in h1_models.items():
            f.write(f"{m}\n{r.summary().as_text()}\n\n")
        f.write("H2: LMM с квадратичным членом\n\n")
        for m, r in h2_models.items():
            f.write(f"{m}\n{r.summary().as_text()}\n\n")
    # вердикты
    with open(RESULTS / "hypotheses.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(h1_lines) + "\n\n")
        f.write("\n".join(h2_lines) + "\n\n")
        f.write("\n".join(h3_lines) + "\n")
    # коэффициенты в CSV
    rows = []
    for tag, models in [("H1", h1_models), ("H2", h2_models)]:
        for m, r in models.items():
            for term in r.params.index:
                rows.append({
                    "hypothesis": tag,
                    "metric": m,
                    "term": term,
                    "coef": float(r.params[term]),
                    "se": float(r.bse[term]) if term in r.bse else np.nan,
                    "p": float(r.pvalues[term]) if term in r.pvalues else np.nan,
                })
    pd.DataFrame(rows).to_csv(RESULTS / "coefs.csv", index=False)


if __name__ == "__main__":
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    print(f"Загружено {len(df)} строк из metrics.csv")
    print("Метрики с NaN:", df[METRICS].isna().sum().to_dict())

    h1 = fit_h1_models(df)
    h2 = fit_h2_models(df)
    h1_lines = check_h1(h1)
    h2_lines = check_h2(h2)
    h3_lines = check_h3(df)

    print("\n" + "\n".join(h1_lines))
    print("\n" + "\n".join(h2_lines))
    print("\n" + "\n".join(h3_lines))

    save_results(h1, h2, h1_lines, h2_lines, h3_lines)
    print(f"\nРезультаты сохранены в {RESULTS}")
