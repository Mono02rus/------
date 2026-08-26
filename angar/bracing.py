"""Продольная схема: ветер на торец, связи покрытия и связи по колоннам.

ПОЧЕМУ ЗДЕСЬ НЕТ 3D-МОДЕЛИ. `anastruct` — плоский солвер, каркас в
пространстве он не собирает. Городить рядом второй FE-движок ради
продольного направления не нужно: продольная схема одноэтажного
каркаса статически определима по построению и считается замкнутыми
формулами, а результат проверяется той же арифметикой, что и вручную.

Путь ветровой силы с торца — цепочка, и каждое звено считается явно:

1. торцевая стена собирает `w` с площади торца (стена + сегмент свода);
2. торцевой фахверк опирается низом на фундамент, верхом на связевую
   ферму покрытия, поэтому наверх уходит половина силы;
3. связевая ферма покрытия — горизонтальная балка на двух опорах,
   опоры это вертикальные связевые блоки по колоннам;
4. вертикальный связевой блок передаёт силу в фундамент через раскосы.

Связи крестовые из круглой стали и работают ТОЛЬКО НА РАСТЯЖЕНИЕ — как
затяжка: сжатый раскос креста провисает, работает противоположный.
Поэтому в раскос идёт вся сила блока, а не половина.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import loads, norms


@dataclass(frozen=True)
class EndWallWind:
    """Ветровая нагрузка на торец здания и её путь наверх."""

    area: float              # площадь торца, м2
    w_norm: float            # нормативное давление, кПа (лоб + отсос)
    w_design: float          # расчётное, кПа
    force_total: float       # полная сила на торец, кН
    force_roof: float        # то же, доля на уровень покрытия, кН
    ce_sum: float            # ce наветренной + |ce| подветренной
    source: str


def end_wall_wind(project: loads.Project) -> EndWallWind:
    """Ветер ВДОЛЬ здания: сила на торец и её доля, идущая в связи.

    Аэродинамика — табл. В.2 СП 20: торец наветренный (зона D, `ce` =
    +0,8) и противоположный подветренный (зона E, `ce` = −0,5). Работают
    они одновременно, поэтому суммарный коэффициент лобового
    сопротивления равен 1,3.

    Эквивалентная высота считается для ПРОДОЛЬНОГО ветра: в п. 11.1.5
    размер `d` — тот, что перпендикулярен потоку, а при ветре вдоль
    здания это пролёт, а не длина. Подставить длину — занизить `ze`.

    [Вывод] Наверх уходит половина силы: торцевой фахверк принят
    разрезным, низом на фундамент, верхом на связевую ферму. Это
    обычная схема, но она инженерное решение, а не требование нормы.
    """
    g = project.geometry
    # площадь торца: прямоугольник стены плюс круговой сегмент свода
    theta = 2 * math.radians(g.alpha_max)
    segment = g.radius ** 2 / 2 * (theta - math.sin(theta))
    area = project.wall_h * project.span + segment

    h = project.wind_reference_height
    ze = norms.equivalent_height(z=h, h=h, d=project.span)
    w0 = norms.wind_pressure(project.wind_region)
    k = norms.wind_k(ze, project.terrain)
    zeta = norms.wind_zeta(ze, project.terrain)
    nu = norms.wind_nu(rho=project.span, chi=h)

    ce_d = norms.aero_wall_ce("D").value
    ce_e = norms.aero_wall_ce("E").value
    ce_sum = ce_d + abs(ce_e)

    wm = w0.value * k.value * ce_sum
    w_norm = wm + wm * zeta.value * nu.value
    w_design = w_norm * norms.GAMMA_F_WIND.value

    total = w_design * area
    return EndWallWind(
        area=area, w_norm=w_norm, w_design=w_design,
        force_total=total, force_roof=total / 2, ce_sum=ce_sum,
        source=(f"{w0.source}; {k.source}; {norms.aero_wall_ce('D').source}; "
                f"ze = {ze:.2f} м при d = пролёт (ветер вдоль здания)"))


@dataclass(frozen=True)
class BraceCheck:
    """Раскос крестовой связи из круглой стали."""

    name: str
    diameter: float          # м
    length: float            # м
    force: float             # растяжение, кН
    sigma: float             # Н/мм2
    limit: float
    slenderness: float               # геометрическая гибкость l/i
    slenderness_limit: float         # табл. 33, поз. 5
    source: str

    @property
    def ratio(self) -> float:
        return self.sigma / self.limit

    @property
    def slenderness_ok(self) -> bool:
        return self.slenderness <= self.slenderness_limit

    @property
    def needs_pretension(self) -> bool:
        """Гибкость выше предела — спасает только преднапряжение.

        Примечание 3 к табл. 33 снимает ограничение гибкости с
        растянутых элементов, подвергнутых предварительному напряжению
        («тяжи с талрепами»). Круглый тяж Ø20 длиной 7 м имеет гибкость
        около 1400 при пределе 400 — без талрепа он табл. 33 не проходит
        ни при какой позиции.
        """
        return not self.slenderness_ok

    @property
    def ok(self) -> bool:
        """Прочность. Гибкость вынесена отдельно намеренно.

        Свести их в один флаг значило бы либо объявить связи негодными
        (хотя с талрепами они штатны), либо молча проглотить гибкость
        1400. Решение о преднапряжении принимает инженер, а движок
        обязан показать оба числа.
        """
        return self.ratio <= 1.0


def _round_bar(force_kn: float, diameter_m: float, length_m: float,
               name: str, *, grade: str, gamma_n_val: float,
               gamma_c: float = 1.0) -> BraceCheck:
    """Проверка круглого тяжа на растяжение, формула (5) СП 16."""
    d_mm = diameter_m * 1e3
    area_mm2 = math.pi * d_mm ** 2 / 4
    steel = norms.steel_resistance(grade, d_mm)
    i_cm = d_mm / 4 / 10                       # радиус инерции круга d/4
    lam_lim = norms.slenderness_limit("связь", tension=True)
    return BraceCheck(
        name=name, diameter=diameter_m, length=length_m, force=force_kn,
        sigma=force_kn * 1e3 / area_mm2,
        limit=steel.Ry * gamma_c / gamma_n_val,
        slenderness=length_m * 100 / i_cm,
        slenderness_limit=lam_lim.value,
        source=f"СП 16, п. 7.1.1, формула (5); {steel.source}; "
               f"гибкость — {lam_lim.source}")


@dataclass(frozen=True)
class BracingResult:
    """Связевой блок целиком: покрытие и колонны."""

    wind: EndWallWind
    blocks: int
    roof_brace: BraceCheck
    column_brace: BraceCheck
    mass_kg: float

    @property
    def ok(self) -> bool:
        return self.roof_brace.ok and self.column_brace.ok


def check_bracing(project: loads.Project, *, diameter: float, blocks: int,
                  gamma_n_val: float, grade: str) -> BracingResult:
    """Связи покрытия и по колоннам под ветер с торца.

    Связевая ферма покрытия — горизонтальная балка пролётом в длину
    здания, опёртая на `blocks` вертикальных связевых блоков. Сила с
    торца делится между блоками поровну, в раскосе блока она целиком:
    крестовая связь из круглой стали сжатия не воспринимает.

    Панель связи — шаг рам, высота — высота стены для вертикального
    блока и пролёт для горизонтального.
    """
    wind = end_wall_wind(project)
    per_block = wind.force_roof / blocks

    # раскос связи покрытия: панель шаг рам на полупролёт
    l_roof = math.hypot(project.bay, project.span / 2)
    n_roof = per_block * l_roof / (project.span / 2)
    roof = _round_bar(n_roof, diameter, l_roof, "связь покрытия",
                      grade=grade, gamma_n_val=gamma_n_val)

    # раскос вертикальной связи по колоннам: панель шаг рам на высоту стены
    l_col = math.hypot(project.bay, project.wall_h)
    n_col = per_block * l_col / project.bay
    column = _round_bar(n_col, diameter, l_col, "связь по колоннам",
                        grade=grade, gamma_n_val=gamma_n_val)

    rho = norms.STEEL_DENSITY.value
    per_m = math.pi * diameter ** 2 / 4 * rho
    # по два раскоса в кресте, блоков `blocks`, и то же по покрытию
    mass = blocks * 2 * (l_roof + l_col) * per_m
    return BracingResult(wind=wind, blocks=blocks, roof_brace=roof,
                         column_brace=column, mass_kg=mass)
