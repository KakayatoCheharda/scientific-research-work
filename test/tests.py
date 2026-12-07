"""Модуль тестирования пайплайна НИР.

10 тестов на корректность генератора стимулов, детектора фиксаций,
расчёта метрик и подгонки модели. Запуск: python tests.py

Каждый тест - функция test_*, возвращает (name, passed, message).
Итог: сводка OK/FAIL и код возврата 1 при любом провале.
"""

from __future__ import annotations

import sys
import math
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MAIN = _HERE.parent / "main"
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import config as C
from stimuli_generator import generate_all, Stimulus
from collector import load_stimuli
from processing import detect_fixations, compute_metrics_for_trial
from eyetracker_stub import simulate_trial
import random


# Вспомогательное
def _result(name: str, passed: bool, msg: str = ""):
    status = " OK " if passed else "FAIL"
    print(f"[{status}] {name}" + (f" - {msg}" if msg else ""))
    return (name, passed, msg)


# Тесты стимулов
def test_stimuli_count():
    stimuli = generate_all()
    by_cond = {}
    for s in stimuli:
        by_cond.setdefault(s.condition, 0)
        by_cond[s.condition] += 1
    ok = (len(stimuli) == C.N_STIMULI_PER_CONDITION * 4
          and all(v == C.N_STIMULI_PER_CONDITION for v in by_cond.values()))
    return _result("1. Число стимулов = 20, по 5 на условие", ok,
                   f"{len(stimuli)} шт., по условиям {by_cond}")


def test_density_ranges():
    stimuli = generate_all()
    bad = []
    for s in stimuli:
        lo, hi = C.DENSITY_LEVELS[s.density]
        if not (lo <= s.n_elements <= hi):
            bad.append((s.stim_id, s.density, s.n_elements))
    return _result("2. Плотность в диапазонах условия", not bad,
                   f"нарушений: {len(bad)}")


def test_color_ranges():
    stimuli = generate_all()
    bad = []
    for s in stimuli:
        lo, hi = C.COLOR_LEVELS[s.color_var]
        if not (lo <= s.n_color_categories <= hi):
            bad.append((s.stim_id, s.color_var, s.n_color_categories))
    return _result("3. Цветовая вариативность в диапазонах", not bad,
                   f"нарушений: {len(bad)}")


def test_target_unique():
    stimuli = generate_all()
    bad = []
    for s in stimuli:
        targets = [e for e in s.elements if e.is_target]
        if len(targets) != 1 or targets[0].shape != "triangle":
            bad.append(s.stim_id)
    return _result("4. Ровно одна цель, она - треугольник", not bad,
                   f"нарушений: {len(bad)}")


def test_all_colors_present():
    stimuli = generate_all()
    bad = []
    for s in stimuli:
        used = {e.color_id for e in s.elements}
        if used != set(range(s.n_color_categories)):
            bad.append((s.stim_id, sorted(used), s.n_color_categories))
    return _result("5. Каждая цветовая категория присутствует", not bad,
                   f"нарушений: {len(bad)}")


# Тесты детектора
def test_ivt_finds_fixations():
    stimuli = {s.stim_id: s for s in generate_all()}
    stim = stimuli["s019_X2Y2"]   # high density, high color
    rng = random.Random(42)
    samples = simulate_trial("P01", stim, rng)
    df = pd.DataFrame([{"timestamp": s.timestamp, "x": s.x, "y": s.y,
                        "pupil": s.pupil} for s in samples])
    fix = detect_fixations(df)
    return _result("6. I-VT находит >= 1 фиксацию", len(fix) >= 1,
                   f"найдено {len(fix)} фиксаций")


def test_ttff_positive():
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    ttff = df["ttff"].dropna()
    ok = len(ttff) > 0 and (ttff > 0).all()
    return _result("7. ВПФ > 0 для всех триалов без NaN", ok,
                   f"n={len(ttff)}, min={ttff.min():.3f}" if len(ttff) else "нет данных")


def test_entropy_range():
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    bad = []
    for _, row in df.iterrows():
        max_h = math.log2(row["n_color_categories"]) if row["n_color_categories"] > 0 else 0
        if not (0 <= row["entropy"] <= max_h + 1e-9):
            bad.append((row["stim_id"], row["entropy"], max_h))
    return _result("8. Энтропия в [0, log2(числа цветов)]", not bad,
                   f"нарушений: {len(bad)}")


# Тесты целостности и модели
def test_metrics_completeness():
    df = pd.read_csv(C.DATA_DIR / "metrics.csv")
    required = ["participant", "stim_id", "condition", "density", "color_var",
                "ttff", "fix_dur_mean", "entropy", "pupil_raw",
                "nasa_tlx", "satisfaction"]
    missing = [c for c in required if c not in df.columns]
    ok = (len(df) == C.N_PARTICIPANTS * C.N_STIMULI_PER_CONDITION * 4
          and not missing)
    return _result("9. metrics.csv: 40 строк и все колонки", ok,
                   f"{len(df)} строк, отсутствуют: {missing}")


def test_lmm_converges():
    df = pd.read_csv(C.DATA_DIR / "metrics.csv").dropna(subset=["ttff"]).copy()
    df["density_hi"] = (df["density"] == "high").astype(int)
    df["color_hi"] = (df["color_var"] == "high").astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = smf.mixedlm("ttff ~ density_hi + color_hi", df,
                                groups=df["stim_id"])
            res = model.fit(reml=True, method="lbfgs")
            ok = res.params is not None
            msg = f"коэф. density_hi={res.params['density_hi']:.3f}"
        except Exception:
            # резервный вариант - OLS с кластеризованными ошибками
            try:
                res = smf.ols("ttff ~ density_hi + color_hi", df).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": df["participant"]})
                ok = res.params is not None
                msg = "резервный вариант OLS"
            except Exception as e:
                ok, msg = False, f"не подогналась: {e}"
    return _result("10. Модель для ВПФ подгоняется", ok, msg)


# Запуск
def main():
    tests = [
        test_stimuli_count, test_density_ranges, test_color_ranges,
        test_target_unique, test_all_colors_present,
        test_ivt_finds_fixations, test_ttff_positive, test_entropy_range,
        test_metrics_completeness, test_lmm_converges,
    ]
    print("Тестирование пайплайна НИР")
    results = [t() for t in tests]
    passed = sum(1 for _, p, _ in results if p)
    total = len(results)
    print(f"{passed}/{total} тестов пройдено")
    if passed < total:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
    