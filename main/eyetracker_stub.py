"""Заглушка айтрекера.

Генерирует поток сырых семплов (timestamp, x, y, pupil_diameter)
для пары (участник, стимул), имитируя реалистичную траекторию взгляда
с заложенными эффектами плотности и цветовой вариативности.
Интерфейс намеренно приближен к «потоку айтрекера»: список словарей,
который collector.py может писать в CSV как есть. При появлении реального
айтрекера этот модуль заменяется на адаптер SDK без изменения остального
пайплайна.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import config as C
from stimuli_generator import Stimulus


@dataclass
class Sample:
    timestamp: float          # сек от начала предъявления стимула
    x: float                  # px
    y: float                  # px
    pupil: float              # мм
    participant: str
    stim_id: str


# Вспомогательные
def _choose_fixation_target(elements, target_eid, n_colors, rng):
    """Выбирает AOI для очередной фиксации.

    Вероятность попадания в дистрактор пропорциональна «размазыванию»
    внимания по цветовым категориям: чем больше n_colors, тем чаще
    фиксации уходят в разные цветовые кластеры, а не в цель.
    """
    # Цель получает вес, падающий с ростом n_colors
    target_weight = 1.0 / (1.0 + C.ENTROPY_COLOR_EFFECT * n_colors)
    weights = []
    for e in elements:
        if e.is_target:
            weights.append(target_weight)
        else:
            # дистракторы притягивают тем сильнее, чем больше цветов
            weights.append((1.0 - target_weight) / max(1, len(elements) - 1))
    r = rng.random() * sum(weights)
    acc = 0.0
    for e, w in zip(elements, weights):
        acc += w
        if r <= acc:
            return e
    return elements[-1]


def _noise(rng: random.Random, sigma: float) -> float:
    return rng.gauss(0.0, sigma)


def _emit_fixation(samples: List[Sample], start_t: float, dur: float,
                   x: float, y: float, pupil: float,
                   participant: str, stim_id: str,
                   rng: random.Random) -> float:
    """Добавляет семплы фиксации. Возвращает время окончания."""
    dt = 1.0 / C.SAMPLE_RATE_HZ
    n = max(1, int(dur / dt))
    t = start_t
    for _ in range(n):
        samples.append(Sample(
            timestamp=t,
            x=x + _noise(rng, C.FIXATION_NOISE_PX),
            y=y + _noise(rng, C.FIXATION_NOISE_PX),
            pupil=pupil + _noise(rng, C.PUPIL_NOISE),
            participant=participant,
            stim_id=stim_id,
        ))
        t += dt
    return t


def _emit_saccade(samples: List[Sample], start_t: float, dur: float,
                  x0: float, y0: float, x1: float, y1: float,
                  pupil: float, participant: str, stim_id: str,
                  rng: random.Random) -> float:
    """Линейная интерполяция между двумя точками (саккада)."""
    dt = 1.0 / C.SAMPLE_RATE_HZ
    n = max(1, int(dur / dt))
    t = start_t
    for i in range(n):
        alpha = i / max(1, n - 1)
        samples.append(Sample(
            timestamp=t,
            x=x0 + alpha * (x1 - x0) + _noise(rng, C.SACCADE_NOISE_PX),
            y=y0 + alpha * (y1 - y0) + _noise(rng, C.SACCADE_NOISE_PX),
            pupil=pupil + _noise(rng, C.PUPIL_NOISE),
            participant=participant,
            stim_id=stim_id,
        ))
        t += dt
    return t


# Основная генерация
def simulate_trial(participant: str, stim: Stimulus,
                   rng: random.Random) -> List[Sample]:
    """Симулирует один триал (предъявление стимула + поиск цели)."""
    # Базовый диаметр зрачка под условие
    pupil = (C.PUPIL_BASE
             + C.PUPIL_DENSITY_EFFECT * (stim.density == "high")
             + C.PUPIL_COLOR_EFFECT * (stim.color_var == "high"))

    # Целевой элемент
    target = next(e for e in stim.elements if e.is_target)

    # 1. Стартовая фиксация в центре
    samples: List[Sample] = []
    t = 0.0
    t = _emit_fixation(samples, t, 0.10,
                       C.SCREEN_W / 2, C.SCREEN_H / 2,
                       pupil, participant, stim.stim_id, rng)

    # 2. TTFF: от старта до первой фиксации на цели
    ttff = (C.TTFF_BASE
            + C.TTFF_DENSITY_EFFECT * (stim.density == "high")
            + C.TTFF_COLOR_EFFECT * (stim.color_var == "high")
            + _noise(rng, 0.05))
    ttff = max(0.15, ttff)
    t = _emit_saccade(samples, t, ttff,
                      C.SCREEN_W / 2, C.SCREEN_H / 2,
                      target.x, target.y,
                      pupil, participant, stim.stim_id, rng)

    # 3. Фиксация на цели
    fix_dur = (C.FIX_DUR_BASE
               + C.FIX_DUR_DENSITY_EFFECT * (stim.density == "high")
               + C.FIX_DUR_COLOR_EFFECT * (stim.color_var == "high")
               + _noise(rng, 0.02))
    fix_dur = max(0.08, fix_dur)
    t = _emit_fixation(samples, t, fix_dur,
                       target.x, target.y,
                       pupil, participant, stim.stim_id, rng)

    # 4. Дополнительные сканирования по дистракторам
    # число зависит от плотности (больше элементов -> больше фиксаций)
    n_scan = 1 + (stim.n_elements // 10)
    prev_x, prev_y = target.x, target.y
    for _ in range(n_scan):
        e = _choose_fixation_target(stim.elements, stim.target_eid,
                                    stim.n_color_categories, rng)
        # саккада к новому элементу
        sacc_dur = rng.uniform(0.03, 0.06)
        t = _emit_saccade(samples, t, sacc_dur,
                          prev_x, prev_y, e.x, e.y,
                          pupil, participant, stim.stim_id, rng)
        # фиксация
        fd = max(0.08, C.FIX_DUR_BASE + _noise(rng, 0.03))
        t = _emit_fixation(samples, t, fd,
                           e.x, e.y, pupil, participant, stim.stim_id, rng)
        prev_x, prev_y = e.x, e.y

    # 5. Возврат к цели перед нажатием
    t = _emit_saccade(samples, t, rng.uniform(0.03, 0.06),
                      prev_x, prev_y, target.x, target.y,
                      pupil, participant, stim.stim_id, rng)
    t = _emit_fixation(samples, t, 0.10,
                       target.x, target.y,
                       pupil, participant, stim.stim_id, rng)
    return samples


def simulate_session(participants: List[str],
                     stimuli: List[Stimulus],
                     seed: int = C.RANDOM_SEED) -> List[Sample]:
    """Генерирует все триалы для всех участников и стимулов."""
    rng = random.Random(seed)
    all_samples: List[Sample] = []
    for participant in participants:
        # порядок стимулов перемешивается для каждого участника
        order = list(stimuli)
        rng.shuffle(order)
        for stim in order:
            all_samples.extend(simulate_trial(participant, stim, rng))
    return all_samples
