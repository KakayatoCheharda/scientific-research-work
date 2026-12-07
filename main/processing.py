"""Модуль обработки сырых данных айтрекера.

Вход:  data/raw_data.csv (семплы), data/trials.csv (факторы по триалу).
Выход: data/metrics.csv — по одному ряду на (participant, stim_id):
       ttff (П2), fix_dur_mean (П3), entropy (П4), pupil_corrected (П5),
       + диагностика (n_fixations, target_hit_ratio) + факторы и П1/П6/П7.

Метод детекции фиксаций: I-VT (velocity threshold identification).
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

import config as C
from collector import load_stimuli
from stimuli_generator import Stimulus, Aoi


# I-VT
def detect_fixations(samples: pd.DataFrame,
                     velocity_threshold: float = C.IVT_VELOCITY_THRESHOLD,
                     min_duration: float = C.IVT_MIN_FIXATION_DUR,
                     window: int = 7,
                     max_gap_samples: int = 5
                     ) -> List[Tuple[float, float, float, float]]:
    """Детектирует фиксации в потоке семплов (отсортированных по t).

    Возвращает список кортежей (t_start, t_end, x_center, y_center).
    Фиксация — максимальный непрерывный отрезок, на котором мгновенная
    скорость взгляда не превышает порог; отрезки короче min_duration
    отбрасываются.
    """
    if len(samples) < window + 2:
        return []
    t = samples["timestamp"].to_numpy()
    x = samples["x"].to_numpy()
    y = samples["y"].to_numpy()

    dt = t[window:] - t[:-window]
    dt[dt <= 0] = 1.0 / C.SAMPLE_RATE_HZ
    dx = x[window:] - x[:-window]
    dy = y[window:] - y[:-window]
    speed = np.sqrt(dx ** 2 + dy ** 2) / dt

    is_fix = speed < velocity_threshold  # длина len(t)-window

    fixations_idx: List[Tuple[int, int]] = []
    start = None
    gap = 0
    for i, flag in enumerate(is_fix):
        if flag:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap > max_gap_samples:
                    end = i - gap + 1 # конец реальной фиксации
                    fixations_idx.append((start, end))
                    start = None
                    gap = 0
    if start is not None:
        fixations_idx.append((start, len(is_fix) - 1))

    # конвертируем индексы в (t_start, t_end, x_center, y_center)
    out: List[Tuple[float, float, float, float]] = []
    for s_idx, e_idx in fixations_idx:
        # компенсируем смещение окна: реальное время фиксации
        # начинается в t[s_idx] и заканчивается в t[e_idx + window]
        t_start = float(t[s_idx])
        t_end = float(t[min(e_idx + window, len(t) - 1)])
        if t_end - t_start < min_duration:
            continue
        x_c = float(x[s_idx:e_idx + window + 1].mean())
        y_c = float(y[s_idx:e_idx + window + 1].mean())
        out.append((t_start, t_end, x_c, y_c))
    return out


def _flush_fixation(t, x, y, start_idx, end_idx, min_duration, out):
    if end_idx - start_idx < 2:
        return
    dur = t[end_idx] - t[start_idx]
    if dur < min_duration:
        return
    out.append((
        float(t[start_idx]),
        float(t[end_idx]),
        float(x[start_idx:end_idx + 1].mean()),
        float(y[start_idx:end_idx + 1].mean()),
    ))


# Привязка фиксаций к AOI
def _point_in_aoi(x: float, y: float, aoi: Aoi) -> bool:
    x0, y0, x1, y1 = aoi.bbox
    return x0 <= x <= x1 and y0 <= y <= y1


def classify_fixations(fixations, stim: Stimulus):
    """Возвращает список (fixation, target: bool, color_id: int | None)."""
    target = next(e for e in stim.elements if e.is_target)
    tx0, ty0 = target.x - target.r, target.y - target.r
    tx1, ty1 = target.x + target.r, target.y + target.r
    result = []
    for fx in fixations:
        _, _, cx, cy = fx
        is_target = (tx0 <= cx <= tx1) and (ty0 <= cy <= ty1)
        # ближайший элемент
        best_e, best_d = None, float("inf")
        for e in stim.elements:
            d = (e.x - cx) ** 2 + (e.y - cy) ** 2
            if d < best_d:
                best_d, best_e = d, e
        result.append((fx, is_target, best_e.color_id))
    return result


# Метрики
def _entropy(counts: List[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def compute_metrics_for_trial(samples: pd.DataFrame,
                              stim: Stimulus) -> dict:
    """П2–П5 для одного триала."""
    fixations = detect_fixations(samples)
    classified = classify_fixations(fixations, stim)

    # П2: TTFF - от начала триала до первой фиксации на цели
    ttff = np.nan
    for fx, is_target, _ in classified:
        if is_target:
            ttff = fx[0]
            break

    # П3: средняя длительность фиксаций, исключая фиксации на цели
    non_target_durs = [fx[1] - fx[0]
                       for fx, is_target, _ in classified if not is_target]
    fix_dur_mean = float(np.mean(non_target_durs)) if non_target_durs else np.nan

    # П4: энтропия по перцептивным AOI
    n_colors = stim.n_color_categories
    counts = [0] * n_colors
    for _, _, cid in classified:
        if cid is not None and 0 <= cid < n_colors:
            counts[cid] += 1
    entropy = _entropy(counts)

    # П5: pupil_corrected = средний pupil - baseline
    pupil_all = samples["pupil"].to_numpy()
    pupil_mean = float(pupil_all.mean()) if len(pupil_all) else np.nan
    pupil_corrected = pupil_mean # временно

    if classified:
        first_fx = classified[0][0]
        t0, t1 = first_fx[0], first_fx[1]
        baseline_samples = samples[(samples["timestamp"] >= t0)
                                   & (samples["timestamp"] <= t1)]
        baseline = (float(baseline_samples["pupil"].mean())
                    if len(baseline_samples) else np.nan)
    else:
        baseline = np.nan
    pupil_corrected = (pupil_mean - baseline
                       if not (np.isnan(pupil_mean) or np.isnan(baseline))
                       else np.nan)

    # Диагностика
    n_target_fix = sum(1 for _, it, _ in classified if it)
    target_hit_ratio = n_target_fix / len(classified) if classified else 0.0

    return {
        "ttff": ttff,
        "fix_dur_mean": fix_dur_mean,
        "entropy": entropy,
        "pupil_corrected": pupil_corrected,
        "pupil_raw": pupil_mean,
        "n_fixations": len(classified),
        "n_target_fixations": n_target_fix,
        "target_hit_ratio": target_hit_ratio,
    }


# Пакетная обработка
def process_all(raw_df: pd.DataFrame,
                trials_df: pd.DataFrame) -> pd.DataFrame:
    stimuli = {s.stim_id: s for s in load_stimuli()}
    rows = []
    grouped = raw_df.groupby(["participant", "stim_id"], sort=False)
    for (participant, stim_id), grp in grouped:
        stim = stimuli[stim_id]
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        # нормируем время триала к 0 на случай, если таймстемпы абсолютные
        grp["timestamp"] = grp["timestamp"] - grp["timestamp"].iloc[0]
        m = compute_metrics_for_trial(grp, stim)
        m["participant"] = participant
        m["stim_id"] = stim_id
        rows.append(m)
    metrics_df = pd.DataFrame(rows)

    metrics_df["pupil_corrected"] = (
            metrics_df["pupil_corrected"]
            - metrics_df.groupby("participant")["pupil_corrected"].transform("mean")
    )

    # присоединяем факторы и П1/П6/П7 из trials.csv
    merged = metrics_df.merge(
        trials_df[["participant", "stim_id", "condition", "density",
                   "color_var", "n_elements", "n_color_categories",
                   "correct", "nasa_tlx", "satisfaction"]],
        on=["participant", "stim_id"], how="left",
    )
    # порядок колонок для читаемости
    cols = ["participant", "stim_id", "condition", "density", "color_var",
            "n_elements", "n_color_categories",
            "ttff", "fix_dur_mean", "entropy", "pupil_corrected", "pupil_raw",
            "n_fixations", "n_target_fixations", "target_hit_ratio",
            "correct", "nasa_tlx", "satisfaction"]
    return merged[cols]


if __name__ == "__main__":
    raw_df = pd.read_csv(C.DATA_DIR / "raw_data.csv")
    trials_df = pd.read_csv(C.DATA_DIR / "trials.csv")
    metrics_df = process_all(raw_df, trials_df)
    out_path = C.DATA_DIR / "metrics.csv"
    metrics_df.to_csv(out_path, index=False)
    print(f"Сохранено: {out_path} ({len(metrics_df)} строк)")

    print("\nСредние метрики по условиям:")
    agg = metrics_df.groupby("condition")[
        ["ttff", "fix_dur_mean", "entropy", "pupil_corrected"]
    ].mean().round(3)
    print(agg.to_string())

    print("\nПропуски (NaN) по метрикам:")
    print(metrics_df[["ttff", "fix_dur_mean", "entropy",
                      "pupil_corrected"]].isna().sum().to_string())

    print("\nДиагностика I-VT:")
    print("  медиана n_fixations:",
          metrics_df["n_fixations"].median())
    print("  триалов с n_fixations == 0:",
          (metrics_df["n_fixations"] == 0).sum(), "из", len(metrics_df))
