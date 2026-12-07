"""Модуль анализа: ЛМСЭ, размеры эффектов, доверительные интервалы,
проверка гипотез H1–H3.

Вход:  data/metrics.csv
Выход: results/lmm_summary.txt      - сводки моделей
       results/effect_sizes.csv     - d Коэна
       results/coefs.csv            - коэффициенты моделей
       results/coefs_with_ci.csv    - коэффициенты с 95% ДИ
       results/hypotheses.txt       - подробные вердикты
       results/hypotheses_table.txt - сводная таблица вердиктов

ЛМСЭ через statsmodels MixedLM:
  фиксированные эффекты = плотность * цвет (для H1)
  случайный эффект = стимул (20 групп)
  при сингулярности - резервный вариант: МНК с кластеризацией по участнику.
Для H2 добавляется квадратичный член числа элементов.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import config as C

warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")

RESULTS = C.RESULTS_DIR
METRICS = ["ttff", "fix_dur_mean", "entropy", "pupil_raw"]


# Общие вспомогательные
def _add_factor_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет бинарные колонки плотности и цвета."""
    out = df.copy()
    out["density_hi"] = (out["density"] == "high").astype(int)
    out["color_hi"] = (out["color_var"] == "high").astype(int)
    return out


def _fit(df: pd.DataFrame, formula: str, groups: str = "stim_id"):
    """Подгонка ЛМСЭ с резервным вариантом МНК.

    Возвращает (результат, название_метода).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = smf.mixedlm(formula, df, groups=df[groups])
            return model.fit(reml=True, method="lbfgs"), "ЛМСЭ"
        except Exception:
            res = smf.ols(formula, df).fit(
                cov_type="cluster", cov_kwds={"groups": df["participant"]})
            return res, "МНК с кластеризацией"


def cohens_d(high: np.ndarray, low: np.ndarray) -> float:
    """d Коэна: (среднее_высокое − среднее_низкое) / объединённое СКО."""
    n1, n2 = len(high), len(low)
    if n1 < 2 or n2 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * high.var(ddof=1) + (n2 - 1) * low.var(ddof=1))
                 / (n1 + n2 - 2))
    if sp == 0:
        return np.nan
    return (high.mean() - low.mean()) / sp


def _interpret_d(d: float) -> str:
    if np.isnan(d):
        return "-"
    a = abs(d)
    if a >= 0.8:
        return "большой"
    if a >= 0.5:
        return "средний"
    if a >= 0.2:
        return "малый"
    return "незначимый"


# H1: ЛМСЭ плотность * цвет
def fit_h1_models(df: pd.DataFrame) -> dict:
    """H1: ЛМСЭ с плотность * цвет для каждой метрики."""
    out = {}
    for m in METRICS:
        sub = _add_factor_columns(df.dropna(subset=[m]))
        formula = f"{m} ~ density_hi * color_hi"
        try:
            res, method = _fit(sub, formula)
            out[m] = (res, method)
        except Exception as e:
            print(f"[H1] {m}: не удалось подогнать модель - {e}")
    return out


# H2: квадратичный член
def fit_h2_models(df: pd.DataFrame) -> dict:
    """H2: квадратичный член числа элементов для ВПФ и диаметра зрачка."""
    out = {}
    for m in ["ttff", "pupil_raw"]:
        sub = _add_factor_columns(df.dropna(subset=[m]))
        sub["n_elem_c"] = sub["n_elements"] - sub["n_elements"].mean()
        sub["n_elem_c2"] = sub["n_elem_c"] ** 2
        formula = f"{m} ~ density_hi + color_hi + n_elem_c + n_elem_c2"
        try:
            res, method = _fit(sub, formula)
            out[m] = (res, method)
        except Exception as e:
            print(f"[H2] {m}: не удалось подогнать модель - {e}")
    return out


# Размеры эффектов
def effect_sizes_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        sub = df.dropna(subset=[m])
        for factor in ["density", "color_var"]:
            hi = sub.loc[sub[factor] == "high", m].to_numpy()
            lo = sub.loc[sub[factor] == "low", m].to_numpy()
            d = cohens_d(hi, lo)
            rows.append({
                "metric": m, "factor": factor,
                "mean_high": hi.mean() if len(hi) else np.nan,
                "mean_low": lo.mean() if len(lo) else np.nan,
                "d_cohen": d,
                "interpretation": _interpret_d(d),
            })
    return pd.DataFrame(rows)


# Коэффициенты с 95% ДИ
def coefs_with_ci(h1_models: dict) -> pd.DataFrame:
    rows = []
    for m, (res, method) in h1_models.items():
        ci = res.conf_int()
        for term in res.params.index:
            rows.append({
                "metric": m, "method": method, "term": term,
                "coef": float(res.params[term]),
                "ci_low": float(ci.loc[term, 0]),
                "ci_high": float(ci.loc[term, 1]),
                "p": float(res.pvalues[term]) if term in res.pvalues else np.nan,
            })
    return pd.DataFrame(rows)


# Вердикты
def _p(res, term):
    return float(res.pvalues[term]) if term in res.pvalues else np.nan


def check_h1(h1_models: dict) -> list[str]:
    lines = ["H1 - гетерогенность эффектов факторов по метрикам:"]
    for m, (r, method) in h1_models.items():
        lines.append(
            f"{m} ({method}): плотность p={_p(r, 'density_hi'):.4f}, "
            f"цвет p={_p(r, 'color_hi'):.4f}, "
            f"взаимод. p={_p(r, 'density_hi:color_hi'):.4f}"
        )
    return lines


def check_h2(h2_models: dict) -> list[str]:
    lines = ["H2 - нелинейность (квадратичный член числа элементов):"]
    for m, (r, method) in h2_models.items():
        p = _p(r, "n_elem_c2")
        verdict = "подтверждена" if (not np.isnan(p) and p < 0.05) else "не подтверждена"
        lines.append(f"{m} ({method}): p(n_elem_c2)={p:.4f} - {verdict}")
    return lines


def check_h3(df: pd.DataFrame) -> list[str]:
    lines = ["H3 - расхождение субъективной и объективной нагрузки:"]
    sub = df.dropna(subset=["nasa_tlx", "pupil_raw"])
    if len(sub) < 3:
        lines.append("недостаточно данных для корреляции")
        return lines
    rho, p = stats.spearmanr(sub["nasa_tlx"], sub["pupil_raw"])
    lines.append(f"Спирмен rho={rho:.3f}, p={p:.4f} (n={len(sub)})")
    sub2 = sub.copy()
    sub2["density_hi"] = (sub2["density"] == "high").astype(int)
    rho2, p2 = stats.spearmanr(sub2["nasa_tlx"], sub2["density_hi"])
    lines.append(f"Спирмен NASA-TLX vs плотность: rho={rho2:.3f}, p={p2:.4f}")
    lines.append("H3 подтверждается, если |rho| мал (p > 0.05) при том, "
                 "что плотность значимо влияет на диаметр зрачка (см. H1).")
    return lines


def summary_table(h1_lines, h2_lines, h3_lines) -> str:
    """Сводная таблица вердиктов для главы."""
    def verdict_from(lines, marker):
        for ln in lines:
            if marker in ln.lower():
                return "подтверждена" if "подтверждена" in ln and "не " not in ln else "не подтверждена"
        return "-"
    out = ["Сводная таблица вердиктов по гипотезам", "=" * 40, ""]
    out += h1_lines + [""]
    out += h2_lines + [""]
    out += h3_lines
    return "\n".join(out)


# Сохранение
def save_results(h1_models, h2_models, eff, coefs, h1_lines, h2_lines, h3_lines):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "lmm_summary.txt", "w", encoding="utf-8") as f:
        f.write("H1: ЛМСЭ плотность * цвет\n\n")
        for m, (r, method) in h1_models.items():
            f.write(f"{m} ({method})\n{r.summary().as_text()}\n\n")
        f.write("H2: ЛМСЭ с квадратичным членом\n\n")
        for m, (r, method) in h2_models.items():
            f.write(f"{m} ({method})\n{r.summary().as_text()}\n\n")

    eff.to_csv(RESULTS / "effect_sizes.csv", index=False)
    coefs.to_csv(RESULTS / "coefs_with_ci.csv", index=False)

    with open(RESULTS / "hypotheses.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(h1_lines) + "\n\n")
        f.write("\n".join(h2_lines) + "\n\n")
        f.write("\n".join(h3_lines) + "\n")

    (RESULTS / "hypotheses_table.txt").write_text(
        summary_table(h1_lines, h2_lines, h3_lines), encoding="utf-8")

    # старый формат coefs.csv - для совместимости
    rows = []
    for tag, models in [("H1", h1_models), ("H2", h2_models)]:
        for m, (r, method) in models.items():
            for term in r.params.index:
                rows.append({
                    "hypothesis": tag, "metric": m, "method": method,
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
    eff = effect_sizes_table(df)
    coefs = coefs_with_ci(h1)
    h1_lines = check_h1(h1)
    h2_lines = check_h2(h2)
    h3_lines = check_h3(df)

    print("\n" + "\n".join(h1_lines))
    print("\n" + "\n".join(h2_lines))
    print("\n" + "\n".join(h3_lines))
    print("\nРазмеры эффектов:")
    print(eff.to_string(index=False))

    save_results(h1, h2, eff, coefs, h1_lines, h2_lines, h3_lines)
    print(f"\nРезультаты сохранены в {RESULTS}")
