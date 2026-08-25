"""Нормативные зависимости, сверенные по тексту документа.

Правило модуля: каждая функция несёт ссылку на пункт и редакцию
документа, по которому сверена. Формула, взятая «по памяти», сюда
не попадает — для таких мест поднимается NotVerified.

Сверено по:
  * sources/sp20-13330-2016-izm6.pdf — СП 20.13330.2016 «Нагрузки и
    воздействия», действующая редакция с Изменениями N 1-6 (последнее —
    05.09.2024). Копия Системы ГАРАНТ.
  * sources/sp16-13330-2017.pdf — СП 16.13330.2017 «Стальные конструкции»,
    с Изменениями N 1-5 и поправками по ИУС N 3, 2024.
  * sources/gost-30245-2012.pdf — ГОСТ 30245-2012, действующая редакция.

Значения сверены дважды и независимо: сначала по копии СП 20 с Изм. 1-3
(чтение формул и таблиц с изображений), затем по редакции с Изм. 1-6
(текстовый слой). Расхождений нет: подраздел Б.2 последний раз менялся
Изменением N 2, все 168 городов табл. К.1 совпали до сотой доли.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"


class NotVerified(Exception):
    """Значение не сверено по тексту норматива — считать нельзя."""


class OutOfScope(Exception):
    """Параметр вне области применения нормы."""


class UnknownSite(Exception):
    """Площадка не опознана — район или город задать явно."""


# --------------------------------------------------------------------------
# Климат площадки. СП 20, п. 10.2 и п. 11.1.3.
# --------------------------------------------------------------------------
#
# П. 10.2 задаёт приоритет источников, и он не «на выбор»:
#   «Нормативное значение веса снегового покрова [...] для отдельных
#    населённых пунктов Российской Федерации принимают в соответствии
#    с приложением К. Для ОСТАЛЬНОЙ территории Российской Федерации
#    [...] следует принимать в зависимости от снегового района
#    по данным таблицы 10.1.»
#
# То есть для города из таблицы К.1 карта районов не применяется вовсе.
# Значения К.1 дробнее районных: Набережные Челны — 2,25 кПа против
# 2,0 кПа по IV району, Петропавловск-Камчатский — 4,10 кПа, что выше
# максимума таблицы 10.1.


@lru_cache(maxsize=1)
def _snow_cities() -> dict[str, tuple[float, str, str]]:
    rows = {}
    with (DATA / "sp20_snow_cities.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["city"].strip().lower()] = (
                float(r["Sg_kPa"]), r["region"], r["source"])
    return rows


@lru_cache(maxsize=1)
def _regions() -> dict[tuple[str, str], tuple[float, str]]:
    rows = {}
    with (DATA / "sp20_regions.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[(r["kind"], r["region"])] = (
                float(r["value_kPa"]), r["source"])
    return rows


@dataclass(frozen=True)
class NormValue:
    """Значение вместе со ссылкой на пункт, откуда взято."""

    value: float
    source: str

    def __float__(self) -> float:
        return self.value


def snow_ground(city: str | None = None,
                region: str | None = None) -> NormValue:
    """Нормативный вес снегового покрова Sg, кПа.

    Город имеет приоритет над районом — так требует п. 10.2. Если город
    задан, но в таблице К.1 отсутствует, нужен район: молча падать на
    карту нельзя, это разные источники с разной точностью.
    """
    if city:
        hit = _snow_cities().get(city.strip().lower())
        if hit:
            return NormValue(hit[0], hit[2])
        if not region:
            raise UnknownSite(
                f"«{city}» нет в табл. К.1 СП 20. Определите снеговой район "
                f"по карте 1 прил. Е и задайте его явно параметром region.")
    if not region:
        raise UnknownSite("не задан ни город из табл. К.1, ни снеговой район")
    try:
        val, src = _regions()[("snow", region)]
    except KeyError:
        raise OutOfScope(f"снеговой район «{region}» не из I...VIII") from None
    return NormValue(val, src)


def wind_pressure(region: str) -> NormValue:
    """Нормативное давление ветра w0, кПа, по ветровому району (табл. 11.1).

    Пофамильной таблицы городов для ветра СП 20 не даёт — только карта 2
    прил. Е, поэтому район задаётся явно и остаётся на ответственности
    того, кто читал карту.
    """
    try:
        val, src = _regions()[("wind", region)]
    except KeyError:
        raise OutOfScope(
            f"ветровой район «{region}» не из Ia, I...VII") from None
    return NormValue(val, src)


# --------------------------------------------------------------------------
# Снеговая нагрузка. СП 20, приложение Б, п. Б.2 «Здания со сводчатыми и
# близкими к ним по очертанию покрытиями», рисунок Б.2, формула (Б.1).
# Подраздел Б.2 — в редакции Изм. N 2.
# --------------------------------------------------------------------------
#
# Дословно по (Б.1):
#     mu_1 = cos(1,5 * alpha)
#     mu_2 = 2 * sin(3 * alpha)
# где alpha — уклон покрытия в градусах, значения вычисляются в каждой
# точке покрытия. При alpha >= 60 град mu_1 = 0 и mu_2 = 0.
#
# Для сводчатых поверхностей кругового очертания mu_2 вычисляются в точках
# с уклоном alpha = 30 град, alpha = 60 град и в крайнем сечении покрытия
# (точки A, B и C на рисунке Б.2); промежуточные значения определяются
# линейной интерполяцией.
#
# Ограничений по стреле подъёма f/l подраздел Б.2 не содержит. Диапазон
# 1/8...1/5, фигурировавший в расчёте ред. 2 как «табулированная область
# схемы Г.1», в этой редакции отсутствует: схемы снеговых нагрузок лежат
# в приложении Б, а приложение Г — это температура почвы.

ALPHA_ZERO = 60.0   # град, порог обнуления mu по Б.2


def mu1(alpha_deg: float) -> float:
    """Вариант 1 (симметричный) по (Б.1): mu_1 = cos(1,5*alpha)."""
    if alpha_deg >= ALPHA_ZERO:
        return 0.0
    return math.cos(math.radians(1.5 * alpha_deg))


def mu2(alpha_deg: float) -> float:
    """Вариант 2 (несимметричный) по (Б.1): mu_2 = 2*sin(3*alpha).

    Для покрытий некругового очертания применяется в каждой точке.
    Для кругового очертания вычисляется только в узловых точках A, B, C —
    см. mu2_circular_profile.
    """
    if alpha_deg >= ALPHA_ZERO:
        return 0.0
    return 2.0 * math.sin(math.radians(3.0 * alpha_deg))


# --------------------------------------------------------------------------
# Устойчивость при центральном сжатии. СП 16.13330.2017 (Изм. 1-5), п. 7.1.3,
# формулы (8) и (9), табл. 7, табл. Д.1.
# --------------------------------------------------------------------------
#
# Дословно, с. 21:
#     phi = 0,5 * (delta - sqrt(delta^2 - 39,48*lb^2)) / lb^2          (8)
#     delta = 9,87 * (1 - alpha + beta*lb) + lb^2                      (9)
#     lb = lambda * sqrt(Ry/E)   — УСЛОВНАЯ гибкость
#
# Формула (8) действует при lb >= 0,6. При lb < 0,6 для типов a и b phi = 1.
# Значения phi по (8) принимаются не более 7,6/lb^2 при lb свыше 3,8; 4,4
# и 5,8 для типов a, b и c соответственно.
#
# ВАЖНО — расхождение с расчётом ред. 2. В `legacy/raschet_fermy.py`
# захардкожена таблица phi по ГЕОМЕТРИЧЕСКОЙ гибкости lambda = 0...200.
# Это формат старого СНиП II-23-81*. СП 16.13330.2017 индексирует phi
# условной гибкостью lb = 0,4...10,0, и значения другие.
#
# Тип сечения по табл. 7 (с. 22), определяется рисунком:
#   a (0,03 / 0,06) — круглая труба и прямоугольная труба с ЗАКРУГЛЁННЫМИ
#                     углами, т.е. геометрия гнутосварного профиля ГОСТ 30245;
#   b (0,04 / 0,09) — пакет листов, двутавры, коробчатые сечения с ОСТРЫМИ
#                     углами (сварные из листа), кресты, уголки, тавры;
#   c (0,04 / 0,14) — двутавры с развитыми полками, швеллеры, часть тавров.
#
# Расчёт ред. 2 принял для труб ГОСТ 30245 тип «b». По рисунку табл. 7 это
# ближе к «a». Ошибка в безопасную сторону (phi_b < phi_a), но сечение
# недоиспользуется. Классификация сделана ПО РИСУНКУ, словами в таблице она
# не подписана, поэтому подлежит подтверждению инженером — см. SECTION_TYPES.

SECTION_TYPES = {
    "a": (0.03, 0.06, 3.8),
    "b": (0.04, 0.09, 4.4),
    "c": (0.04, 0.14, 5.8),
}
PHI_SOURCE = "СП 16.13330.2017 (Изм. 1-5), п. 7.1.3, формулы (8), (9), табл. 7"


def slenderness_bar(lam: float, ry: float, e: float = 2.06e5) -> float:
    """Условная гибкость lb = lambda*sqrt(Ry/E). Ry и E в Н/мм2."""
    return lam * math.sqrt(ry / e)


def phi(lambda_bar: float, section_type: str = "a") -> NormValue:
    """Коэффициент устойчивости при центральном сжатии по формуле (8).

    Аргумент — УСЛОВНАЯ гибкость. Геометрическую сначала пересчитать
    через slenderness_bar, иначе результат не имеет смысла.
    """
    try:
        alpha, beta, cap_from = SECTION_TYPES[section_type]
    except KeyError:
        raise OutOfScope(
            f"тип сечения «{section_type}» не из a, b, c") from None

    lb = lambda_bar
    if lb < 0.6 and section_type in ("a", "b"):
        return NormValue(1.0, PHI_SOURCE + " (при lb < 0,6 phi = 1)")
    # Для типа c такого упрощения норма не даёт, и формула (8) при lb < 0,6
    # работает: при lb = 0,4 она даёт 0,984 — ровно табличное значение.

    delta = 9.87 * (1 - alpha + beta * lb) + lb ** 2
    disc = delta ** 2 - 39.48 * lb ** 2
    if disc < 0:
        raise OutOfScope(f"подкоренное выражение отрицательно при lb = {lb}")
    val = 0.5 * (delta - math.sqrt(disc)) / lb ** 2

    # Норма говорит «свыше 3,8; 4,4 и 5,8», но табл. Д.1 применяет потолок
    # уже В самих этих точках: для типа a при lb = 3,8 табличное 0,526 равно
    # 7,6/3,8^2 = 0,5263, тогда как формула (8) даёт 0,5306. Поэтому >=.
    if lb >= cap_from:
        val = min(val, 7.6 / lb ** 2)
    return NormValue(val, PHI_SOURCE)


@lru_cache(maxsize=1)
def _phi_table() -> list[tuple[float, float, float, float]]:
    """Табл. Д.1 — для сверки формулы, а не для расчёта."""
    rows = []
    with (DATA / "sp16_phi.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["lambda_bar"]), float(r["phi_a"]),
                         float(r["phi_b"]), float(r["phi_c"])))
    return rows


# --------------------------------------------------------------------------
# Сортамент гнутосварных профилей. ГОСТ 30245-2012, табл. 1 (квадратные)
# и табл. 2 (прямоугольные). Разобран tools/parse_gost30245.py с проверкой
# каждой строки тождествами W = 2I/b, i = sqrt(I/A), m = A*0,785.
# --------------------------------------------------------------------------
#
# Соглашение ГОСТ: в обозначении первым идёт БОЛЬШИЙ размер — высота h
# вдоль оси x-x. Ix и Wx относятся к ней.
#
# Минимальный квадратный профиль в ГОСТ 30245-2012 — 40x40. Сечений
# 25x25 и подобных здесь нет: они лежат в стандартах на профили ОБЩЕГО
# назначения (ГОСТ 25577, ГОСТ 8639), которые для строительных
# конструкций не предназначены. Расчёт ред. 2 применил 25x25x2 в решётке
# прогона-фермы — это выход за сортамент ГОСТ 30245.


@dataclass(frozen=True)
class Profile:
    """Позиция сортамента. Габариты мм, характеристики см."""

    b: float          # ширина (меньший размер), мм
    h: float          # высота вдоль оси x-x (больший размер), мм
    t: float          # толщина стенки, мм
    A: float          # площадь, см2
    Ix: float         # момент инерции, см4
    Wx: float         # момент сопротивления, см3
    ix: float         # радиус инерции, см
    mass: float       # масса 1 м, кг
    source: str

    @property
    def name(self) -> str:
        kind = "□" if self.b == self.h else "▭"
        return f"{kind}{self.h:.0f}x{self.b:.0f}x{self.t:g}"

    @property
    def is_square(self) -> bool:
        return self.b == self.h


@lru_cache(maxsize=1)
def sortament() -> tuple[Profile, ...]:
    """Весь сортамент ГОСТ 30245-2012, отсортированный по массе."""
    out = []
    with (DATA / "gost30245_2012.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append(Profile(
                b=float(r["b_mm"]), h=float(r["h_mm"]), t=float(r["t_mm"]),
                A=float(r["A_cm2"]), Ix=float(r["Ix_cm4"]),
                Wx=float(r["Wx_cm3"]), ix=float(r["ix_cm"]),
                mass=float(r["mass_kg_m"]), source=r["source"]))
    return tuple(sorted(out, key=lambda p: p.mass))


def find_profile(h: float, b: float, t: float) -> Profile:
    """Позиция по габаритам. Порядок h и b неважен."""
    for p in sortament():
        if {p.h, p.b} == {float(h), float(b)} and p.t == float(t):
            return p
    raise OutOfScope(
        f"профиля {h:g}x{b:g}x{t:g} нет в ГОСТ 30245-2012. "
        f"Минимальный квадратный — 40x40; сечения меньше лежат в "
        f"стандартах на профили общего назначения и для строительных "
        f"конструкций не нормированы.")


@dataclass(frozen=True)
class VaultGeometry:
    """Круговой свод: пролёт и стрела подъёма, мм."""

    span: float
    rise: float

    @property
    def radius(self) -> float:
        return (self.span ** 2 / 4 + self.rise ** 2) / (2 * self.rise)

    @property
    def alpha_max(self) -> float:
        """Уклон в крайнем сечении (в пяте), град."""
        return math.degrees(math.asin(self.span / 2 / self.radius))

    def alpha_at(self, x: float) -> float:
        """Уклон, град, в точке с горизонтальной координатой x от пяты."""
        dx = x - self.span / 2
        return math.degrees(math.asin(abs(dx) / self.radius))

    def x_at_alpha(self, alpha_deg: float) -> float:
        """Координата от пяты для заданного уклона, ближняя к левой пяте."""
        if alpha_deg > self.alpha_max:
            raise OutOfScope(
                f"уклон {alpha_deg:.1f} град не достигается: "
                f"максимум по дуге {self.alpha_max:.2f} град")
        return self.span / 2 - self.radius * math.sin(math.radians(alpha_deg))


def mu2_circular_nodes(geom: VaultGeometry) -> list[tuple[float, float]]:
    """Узловые точки эпюры mu_2 для кругового свода: [(x от пяты, mu_2)].

    По Б.2 значения вычисляются в точках с уклоном 30 и 60 град и в
    крайнем сечении (A, B, C). Если дуга не доходит до 60 град — точка B
    на покрытии отсутствует, и крайним оказывается сечение в пяте.
    Между узлами — линейная интерполяция.
    """
    nodes: list[tuple[float, float]] = []
    half = geom.span / 2

    # C — крайнее сечение, пята
    nodes.append((0.0, mu2(geom.alpha_max)))
    # B — alpha = 60 град, только если дуга до него доходит
    if geom.alpha_max > ALPHA_ZERO:
        nodes.append((geom.x_at_alpha(ALPHA_ZERO), 0.0))
    # A — alpha = 30 град
    if geom.alpha_max >= 30.0:
        nodes.append((geom.x_at_alpha(30.0), mu2(30.0)))
    # конёк, alpha = 0
    nodes.append((half, mu2(0.0)))

    nodes.sort(key=lambda p: p[0])
    return nodes


def mu2_at(geom: VaultGeometry, x: float) -> float:
    """mu_2 в точке x от пяты — линейная интерполяция между узлами A, B, C.

    Для правой половины по рисунку Б.2 вариант 2 применяется 0,5*mu_2;
    масштабирование делает вызывающий код (loads.py), здесь — только
    эпюра левой, полностью загруженной половины, зеркальная относительно
    конька.
    """
    half = geom.span / 2
    xx = x if x <= half else geom.span - x
    nodes = mu2_circular_nodes(geom)

    if xx <= nodes[0][0]:
        return nodes[0][1]
    for (x1, m1), (x2, m2) in zip(nodes, nodes[1:]):
        if x1 <= xx <= x2:
            if x2 == x1:
                return m2
            return m1 + (m2 - m1) * (xx - x1) / (x2 - x1)
    return nodes[-1][1]
