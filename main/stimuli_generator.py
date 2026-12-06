"""Генератор синтетических интерфейсов по факторному плану 2x2.

Для каждого стимула
  * генерируется PNG с элементами (формы + цвета);
  * формируется запись в манифесте: id, условие, координаты AOI
    (функциональные: цель/дистракторы; перцептивные: цветовые кластеры),
    целевой элемент, число элементов, число цветовых категорий.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

import config as C


# Структуры данных
@dataclass
class Element:
    eid: int
    x: int
    y: int
    r: int
    color: Tuple[int, int, int]
    color_id: int          # индекс цветовой категории
    shape: str             # "circle" | "square" | "triangle"
    is_target: bool = False


@dataclass
class Aoi:
    name: str
    kind: str              # "functional" | "perceptual"
    bbox: Tuple[int, int, int, int]   # x0, y0, x1, y1


@dataclass
class Stimulus:
    stim_id: str
    condition: str         # X1Y1..X2Y2
    density: str           # "low" | "high"
    color_var: str         # "low" | "high"
    n_elements: int
    n_color_categories: int
    target_eid: int
    image_path: str
    elements: List[Element] = field(default_factory=list)
    aois: List[Aoi] = field(default_factory=list)


# Вспомогательные функции
def _bbox_for_element(e: Element) -> Tuple[int, int, int, int]:
    return (e.x - e.r, e.y - e.r, e.x + e.r, e.y + e.r)


def _random_positions(n: int, rng: random.Random, radii: List[int]
                      ) -> List[Tuple[int, int]]:
    """Случайные непересекающиеся позиции в пределах рабочей области."""
    positions: List[Tuple[int, int]] = []
    x_min, x_max = C.MARGIN, C.SCREEN_W - C.MARGIN
    y_min, y_max = C.MARGIN, C.SCREEN_H - C.MARGIN
    attempts = 0
    while len(positions) < n and attempts < n * 500:
        attempts += 1
        r = radii[len(positions)]
        x = rng.randint(x_min + r, x_max - r)
        y = rng.randint(y_min + r, y_max - r)
        ok = True
        for (px, py), pr in zip(positions, radii[:len(positions)]):
            if (x - px) ** 2 + (y - py) ** 2 < (max(r, pr) * 2 + C.MIN_ELEMENT_DIST) ** 2:
                ok = False
                break
        if ok:
            positions.append((x, y))
    if len(positions) < n:
        raise RuntimeError(f"Не удалось разместить {n} элементов (получено {len(positions)})")
    return positions


def _draw_element(draw: ImageDraw.ImageDraw, e: Element):
    x0, y0, x1, y1 = _bbox_for_element(e)
    if e.shape == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=e.color)
    elif e.shape == "square":
        draw.rectangle([x0, y0, x1, y1], fill=e.color)
    elif e.shape == "triangle":
        draw.polygon([(e.x, y0), (x0, y1), (x1, y1)], fill=e.color)
    else:
        raise ValueError(e.shape)


# Генерация одного стимула
def generate_stimulus(stim_id: str, condition: str,
                      rng: random.Random) -> Stimulus:
    density, color_var = C.CONDITIONS[condition]

    # Число элементов и цветовых категорий — случайно из диапазона условия
    n_elements = rng.randint(*C.DENSITY_LEVELS[density])
    n_colors = rng.randint(*C.COLOR_LEVELS[color_var])

    palette = C.BASE_PALETTE[:n_colors]
    # Перемешиваем палитру, чтобы цветовые категории не коррелировали с формой
    rng.shuffle(palette)

    radii = [rng.randint(*C.ELEMENT_RADIUS) for _ in range(n_elements)]
    positions = _random_positions(n_elements, rng, radii)

    # Назначение цветов
    color_ids: List[int] = list(range(n_colors))
    while len(color_ids) < n_elements:
        color_ids.append(rng.randrange(n_colors))
    rng.shuffle(color_ids)

    # Цель: треугольник уникального цвета.
    # Выбираем цвет цели - один из palette; все остальные элементы этого
    # цвета делаем дистракторами другого типа (не треугольник), чтобы цель
    # была единственным треугольником этого цвета.
    target_color_idx = rng.randrange(n_colors)
    target_color = palette[target_color_idx]
    target_eid = next(i for i, cid in enumerate(color_ids) if cid == target_color_idx)

    elements: List[Element] = []
    target_assigned = False
    for i, ((x, y), r, cid) in enumerate(zip(positions, radii, color_ids)):
        shape = "triangle" if i == target_eid else rng.choice(C.SHAPES[:2])
        elements.append(Element(
            eid=i, x=x, y=y, r=r,
            color=palette[cid],
            color_id=cid,
            shape=shape,
            is_target=(i == target_eid),
        ))

        color_idx = rng.randrange(n_colors)
        color = palette[color_idx]
        shape = rng.choice(C.SHAPES[:2])  # circle / square для дистракторов
        if not target_assigned and color_idx == target_color_idx:
            # делаем этот элемент целью
            shape = "triangle"
            elements.append(Element(i, x, y, r, color, color_idx, shape, True))
            target_assigned = True
        else:
            elements.append(Element(i, x, y, r, color, color_idx, shape, False))

    # Рендер
    img = Image.new("RGB", (C.SCREEN_W, C.SCREEN_H), C.BACKGROUND)
    draw = ImageDraw.Draw(img)
    for e in elements:
        _draw_element(draw, e)
    img_path = C.STIMULI_DIR / f"{stim_id}.png"
    img.save(img_path)

    # AOI
    aois: List[Aoi] = []
    target = next(e for e in elements if e.is_target)
    aois.append(Aoi(name="target", kind="functional",
                    bbox=_bbox_for_element(target)))
    for e in elements:
        if not e.is_target:
            aois.append(Aoi(name=f"distractor_{e.eid}", kind="functional",
                            bbox=_bbox_for_element(e)))
    # Перцептивные AOI: объединяем bbox по цветовым категориям
    for cid in range(n_colors):
        elems = [e for e in elements if e.color_id == cid]
        x0 = min(e.x - e.r for e in elems)
        y0 = min(e.y - e.r for e in elems)
        x1 = max(e.x + e.r for e in elems)
        y1 = max(e.y + e.r for e in elems)
        aois.append(Aoi(name=f"color_{cid}", kind="perceptual",
                        bbox=(x0, y0, x1, y1)))

    return Stimulus(
        stim_id=stim_id,
        condition=condition,
        density=density,
        color_var=color_var,
        n_elements=n_elements,
        n_color_categories=n_colors,
        target_eid=target.eid,
        image_path=str(img_path.relative_to(C.ROOT)),
        elements=elements,
        aois=aois,
    )


# Пакетная генерация
def generate_all(seed: int = C.RANDOM_SEED) -> List[Stimulus]:
    rng = random.Random(seed)
    stimuli: List[Stimulus] = []
    idx = 0
    for condition in C.CONDITIONS:
        for _ in range(C.N_STIMULI_PER_CONDITION):
            stim_id = f"s{idx:03d}_{condition}"
            stimuli.append(generate_stimulus(stim_id, condition, rng))
            idx += 1
    return stimuli


def save_manifest(stimuli: List[Stimulus], path: Path):
    payload = []
    for s in stimuli:
        d = asdict(s)
        payload.append(d)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    stimuli = generate_all()
    manifest_path = C.STIMULI_DIR / "stimuli_manifest.json"
    save_manifest(stimuli, manifest_path)
    print(f"Сгенерировано {len(stimuli)} стимулов.")
    print(f"Манифест: {manifest_path}")
    # Краткая сводка по условиям
    for cond in C.CONDITIONS:
        sub = [s for s in stimuli if s.condition == cond]
        print(f"  {cond}: {len(sub)} шт., "
              f"элементов {min(s.n_elements for s in sub)}–{max(s.n_elements for s in sub)}, "
              f"цветов {min(s.n_color_categories for s in sub)}–{max(s.n_color_categories for s in sub)}")
