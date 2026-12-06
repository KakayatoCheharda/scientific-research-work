"""Модуль сбора данных.

Связывает стимулы (манифест), симулятор айтрекера и поведенческие/
субъективные метрики. На выходе - два файла:
  * data/raw_data.csv - сырые семплы айтрекера (timestamp, x, y, pupil,
                          participant, stim_id);
  * data/trials.csv - по одному ряду на триал: participant, stim_id,
                          condition, correct, nasa_tlx,
                          satisfaction и справочные поля.
При появлении реального айтрекера меняется только источник семплов:
интерфейс simulate_session остаётся тем же.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import List

import pandas as pd

import config as C
from stimuli_generator import Stimulus, Element, Aoi
from eyetracker_stub import simulate_session, Sample


# Десериализация манифеста
def load_stimuli(manifest_path: Path | None = None) -> List[Stimulus]:
    path = manifest_path or (C.STIMULI_DIR / "stimuli_manifest.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    stimuli: List[Stimulus] = []
    for d in raw:
        elements = [Element(**e) for e in d["elements"]]
        # tuple-поля Aoi.bbox восстанавливаем из списка
        aois = []
        for a in d["aois"]:
            aois.append(Aoi(name=a["name"], kind=a["kind"],
                            bbox=tuple(a["bbox"])))
        stimuli.append(Stimulus(
            stim_id=d["stim_id"],
            condition=d["condition"],
            density=d["density"],
            color_var=d["color_var"],
            n_elements=d["n_elements"],
            n_color_categories=d["n_color_categories"],
            target_eid=d["target_eid"],
            image_path=d["image_path"],
            elements=elements,
            aois=aois,
        ))
    return stimuli


# Поведенческие и субъективные метрики
def _simulate_response(stim: Stimulus, rng: random.Random
                       ) -> tuple[bool, float]:
    """Имитирует ответ участника

    Вероятность правильного ответа падает с ростом плотности и цветовой
    вариативности. Время ответа растёт с обоими факторами. Эти значения
    не используются processing.py - они нужны только для П1 и для
    заполнения trials.csv.
    """
    p_correct = 0.97
    if stim.density == "high":
        p_correct -= 0.08
    if stim.color_var == "high":
        p_correct -= 0.04
    correct = rng.random() < p_correct

    rt = 1.2
    if stim.density == "high":
        rt += 0.6
    if stim.color_var == "high":
        rt += 0.2
    rt += rng.gauss(0, 0.15)
    rt = max(0.4, rt)
    return correct, rt


def _simulate_nasa(stim: Stimulus, rng: random.Random) -> float:
    val = C.NASA_BASE
    if stim.density == "high":
        val += C.NASA_DENSITY_EFFECT
    if stim.color_var == "high":
        val += C.NASA_COLOR_EFFECT
    val += rng.gauss(0, C.NASA_NOISE)
    return max(0.0, min(100.0, val))


def _simulate_satisfaction(stim: Stimulus, rng: random.Random) -> float:
    val = C.SATISFACTION_BASE
    if stim.density == "high":
        val += C.SATISFACTION_DENSITY_EFFECT
    if stim.color_var == "high":
        val += C.SATISFACTION_COLOR_EFFECT
    val += rng.gauss(0, C.SATISFACTION_NOISE)
    return max(1.0, min(20.0, val))


# Сбор
def collect(participants: List[str] | None = None,
            seed: int = C.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    participants = participants or [f"P{i+1:02d}" for i in range(C.N_PARTICIPANTS)]
    stimuli = load_stimuli()

    # 1. Сырые семплы
    samples: List[Sample] = simulate_session(participants, stimuli, seed=seed)
    raw_df = pd.DataFrame([asdict(s) for s in samples])

    # 2. По-триальные метрики
    rng = random.Random(seed + 1)
    trial_rows = []
    for p in participants:
        for stim in stimuli:
            correct, rt = _simulate_response(stim, rng)
            trial_rows.append({
                "participant": p,
                "stim_id": stim.stim_id,
                "condition": stim.condition,
                "density": stim.density,
                "color_var": stim.color_var,
                "n_elements": stim.n_elements,
                "n_color_categories": stim.n_color_categories,
                "correct": int(correct),
                "response_time": rt,
                "nasa_tlx": _simulate_nasa(stim, rng),
                "satisfaction": _simulate_satisfaction(stim, rng),
            })
    trials_df = pd.DataFrame(trial_rows)
    return raw_df, trials_df


def save(raw_df: pd.DataFrame, trials_df: pd.DataFrame):
    raw_path = C.DATA_DIR / "raw_data.csv"
    trials_path = C.DATA_DIR / "trials.csv"
    raw_df.to_csv(raw_path, index=False)
    trials_df.to_csv(trials_path, index=False)
    print(f"Сохранено: {raw_path}  ({len(raw_df)} семплов)")
    print(f"Сохранено: {trials_path} ({len(trials_df)} триалов)")


if __name__ == "__main__":
    raw_df, trials_df = collect()
    save(raw_df, trials_df)
    # краткая диагностика
    print("\nСемплов на триал (в среднем):",
          round(len(raw_df) / len(trials_df), 1))
    print("Средний NASA-TLX по условиям:")
    print(trials_df.groupby("condition")["nasa_tlx"].mean().round(2).to_string())
    print("\nДоля правильных по условиям:")
    print(trials_df.groupby("condition")["correct"].mean().round(3).to_string())
