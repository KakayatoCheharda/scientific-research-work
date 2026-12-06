"""Центральная конфигурация исследования.
"""
from pathlib import Path

# Пути
ROOT = Path(__file__).resolve().parent
STIMULI_DIR = ROOT / "stimuli"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
for _d in (STIMULI_DIR, DATA_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)

# Факторный план 2x2
# Плотность элементов: низкая и высокая
# Из диапазона берётся случайное число
DENSITY_LEVELS = {
    "low": (8, 12),
    "high": (24, 30),
}
# Цветовая вариативность
COLOR_LEVELS = {
    "low": (2, 3),
    "high": (6, 8),
}

# Условия
CONDITIONS = {
    "X1Y1": ("low", "low"),
    "X1Y2": ("low", "high"),
    "X2Y1": ("high", "low"),
    "X2Y2": ("high", "high"),
}

# Параметры стимула
SCREEN_W, SCREEN_H = 1920, 1080
MARGIN = 80                      # отступ от края экрана
ELEMENT_RADIUS = (22, 34)        # радиус элементов, px
MIN_ELEMENT_DIST = 70            # мин. расстояние между центрами, px

# Равная яркость/контраст: цвета подобраны так, чтобы светимость была сопоставимой.
# Значения HSL -> RGB считаются в генераторе.
BASE_PALETTE = [
    (230, 60, 60),    # красный
    (60, 160, 60),    # зелёный
    (60, 90, 220),    # синий
    (230, 180, 40),   # жёлтый
    (160, 60, 200),   # фиолетовый
    (40, 190, 190),   # бирюзовый
    (230, 130, 40),   # оранжевый
    (200, 60, 140),   # розовый
]
BACKGROUND = (245, 245, 245)

# Формы элементов - для дистракторов и цели
SHAPES = ["circle", "square", "triangle"]

# Правило цели: единственный треугольник заданного цвета среди кругов и квадратов.
# Цвет цели выбирается из палитры условия.

# Параметры сессии
# Пилот: сколько участников и сколько стимулов на условие
N_PARTICIPANTS = 2
N_STIMULI_PER_CONDITION = 5
RANDOM_SEED = 42

# Симулятор айтрекера (заглушка)
SAMPLE_RATE_HZ = 120             # частота сырых семплов
FIXATION_NOISE_PX = 6            # шум координат внутри фиксации
SACCADE_NOISE_PX = 4

# Заложенные эффекты
# TTFF (время до первой фиксации на цели), сек — базовое + добавка от плотности
TTFF_BASE = 0.35
TTFF_DENSITY_EFFECT = 0.45
TTFF_COLOR_EFFECT = 0.10

# Длительность фиксации, сек
FIX_DUR_BASE = 0.18
FIX_DUR_DENSITY_EFFECT = 0.06
FIX_DUR_COLOR_EFFECT = 0.03

# Энтропия распределения фиксаций по цветовым AOI
# (симулятор распределяет фиксации между цветовыми кластерами;
#  чем больше категорий — тем выше энтропия)
ENTROPY_COLOR_EFFECT = 0.12      # добавка к вероятности "размазывания"

# Диаметр зрачка, мм
PUPIL_BASE = 3.2
PUPIL_DENSITY_EFFECT = 0.35
PUPIL_COLOR_EFFECT = 0.20
PUPIL_NOISE = 0.05

# NASA-TLX
NASA_BASE = 35.0
NASA_DENSITY_EFFECT = 18.0
NASA_COLOR_EFFECT = 8.0
NASA_NOISE = 5.0

# Шкала удовлетворённости 1..20
SATISFACTION_BASE = 14.0
SATISFACTION_DENSITY_EFFECT = -2.5
SATISFACTION_COLOR_EFFECT = -1.0
SATISFACTION_NOISE = 1.5

# Обработка
# I-VT: порог скорости для разделения фиксация/саккада, px/сек
IVT_VELOCITY_THRESHOLD = 30.0
IVT_MIN_FIXATION_DUR = 0.08       # сек, мин. длительность фиксации
