"""Конечно-элементная модель поперечной рамы ангара на `anastruct`.

Схема: двухшарнирная арка кругового очертания на стойках, распор погашен
затяжкой на уровне пят. Стойки защемлены в базе, арка примыкает к их
оголовкам шарнирно.

Арка моделируется КРИВОЛИНЕЙНЫМ СТЕРЖНЕМ с приведёнными жёсткостями
сквозной фермы, а не набором стержней пояс-решётка. Почему так на этом
шаге:

* приведённые жёсткости выводятся формулой из площадей поясов
  (`EA = E*2A_п`, `EI = E*(2A_п*(h/2)^2 + 2I_п)`), то есть не требуют
  ничего, кроме сортамента, и проверяются арифметикой;
* стержневая схема сверена на замкнутых решениях (`tests/test_solver_sanity.py`)
  и на эталоне из справочника (`tests/test_etalon_arch.py`), то есть у неё
  уже есть вторая опора;
* усилия в поясах получаются раскладкой `N/2 +- M/h`, как в расчёте ред. 2.

Чего эта модель НЕ даёт и почему это записано в открытые вопросы:
податливости решётки. Явная стержневая ферма — следующий шаг, и он
принесёт собственную вторую опору: распор и глобальный момент двух
моделей обязаны сойтись, а расхождение покажет вклад решётки.

Грабля anastruct, стоившая отладки и закреплённая тестом
`test_load_direction_trap`: вертикальная нагрузка на горизонтальную
проекцию задаётся `direction="y"` с поэлементным `q*cos(alpha)`, иначе
дуга получает нагрузку по своей длине и перегружается на 16 %.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from anastruct import SystemElements

from . import loads, norms

# Модуль упругости в кН/м2: СП 16 даёт 2,06e5 Н/мм2 = 2,06e8 кН/м2.
E_KN_M2 = norms.STEEL_E.value * 1e3


@dataclass(frozen=True)
class Sections:
    """Сечения элементов рамы. Габариты профилей — из сортамента."""

    chord: norms.Profile        # пояс фермы арки
    lattice: norms.Profile      # решётка фермы арки
    column: norms.Profile       # стойка
    truss_h: float              # высота фермы между осями поясов, м
    n_panel: int                # панелей решётки по дуге
    tie_diameter: float         # диаметр круглой затяжки, м

    @property
    def tie_area(self) -> float:
        """Площадь затяжки, м2."""
        return math.pi * self.tie_diameter ** 2 / 4

    @property
    def arch_EA(self) -> float:
        """Приведённая продольная жёсткость фермы: два пояса, кН."""
        return E_KN_M2 * 2 * self.chord.A * 1e-4

    @property
    def arch_EI(self) -> float:
        """Приведённая изгибная жёсткость фермы, кН*м2.

        Теорема Штейнера для двух поясов на плече truss_h:
        I = 2*(I_пояса + A_пояса*(h/2)^2). Собственный момент инерции
        поясов оставлен — на малых высотах фермы он не пренебрежим.
        """
        a = self.chord.A * 1e-4                     # см2 -> м2
        i_own = self.chord.Ix * 1e-8                # см4 -> м4
        return E_KN_M2 * 2 * (i_own + a * (self.truss_h / 2) ** 2)

    @property
    def column_EA(self) -> float:
        return E_KN_M2 * self.column.A * 1e-4

    @property
    def column_EI(self) -> float:
        return E_KN_M2 * self.column.Ix * 1e-8

    @property
    def tie_EA(self) -> float:
        return E_KN_M2 * self.tie_area


# --------------------------------------------------------------------------
# Разбивка свода на ветровые зоны
# --------------------------------------------------------------------------
#
# [Вывод] Рисунок В.5 подписывает три участка — ce1 наветренный, ce2
# средний, ce3 подветренный, — но их границы НИ ТЕКСТОМ П. В.1.3, НИ
# ПОДПИСЯМИ НА СХЕМЕ не заданы. На схеме проведена горизонтальная линия
# на отметке 0,7f над пятой; измерение по изображению даёт отношение
# 0,706 и полухорду, совпадающую с расчётной для этого уровня в пределах
# 2,5 %. Границы приняты по точкам, где свод достигает высоты 0,7f.
#
# Осторожность: та же величина 0,7f фигурирует в тексте как эквивалентная
# высота h = h1 + 0,7f для ze и v, то есть линия может быть проведена и
# ради неё. Совпадение правдоподобно (один уровень служит обеим целям),
# но не доказано, поэтому граница вынесена в параметр и помечена.
WIND_ZONE_RISE_RATIO = 0.7


def wind_zone_bounds(geom: norms.VaultGeometry,
                     level: float = WIND_ZONE_RISE_RATIO) -> tuple[float, float]:
    """Координаты границ ветровых зон свода, м от левой пяты.

    Свод достигает высоты `level*f` при (x - l/2)^2 = R^2 - (R - (1-level)*f)^2.
    """
    r, f = geom.radius, geom.rise
    d = r - (1 - level) * f
    half = math.sqrt(max(r ** 2 - d ** 2, 0.0))
    return geom.span / 2 - half, geom.span / 2 + half


# --------------------------------------------------------------------------
# Сборка модели
# --------------------------------------------------------------------------


@dataclass
class Frame:
    """Собранная схема с картой узлов и элементов.

    Нагрузки НЕ передаются в anastruct сразу: они копятся здесь по
    элементам в глобальных проекциях и уходят одним вызовом в `commit`.
    Причина — грабля, описанная в `commit`.
    """

    ss: SystemElements
    project: loads.Project
    sections: Sections
    arch_elements: tuple[int, ...]
    arch_x: tuple[float, float]        # x левой и правой пяты
    left_column: tuple[int, ...]
    right_column: tuple[int, ...]
    tie: int
    node_left_spring: int
    node_right_spring: int
    qx: dict = None                    # кН/м по глобальной x, по элементам
    qy: dict = None                    # кН/м по глобальной y

    def __post_init__(self):
        if self.qx is None:
            self.qx = {}
        if self.qy is None:
            self.qy = {}

    def arch_cos(self, element_id: int) -> float:
        """cos наклона элемента арки — множитель для нагрузки на проекцию."""
        el = self.ss.element_map[element_id]
        return abs(el.vertex_2.x - el.vertex_1.x) / el.l

    def outward_normal(self, element_id: int) -> tuple[float, float]:
        """Единичная внешняя нормаль элемента: n = (-dy, dx)/L.

        Формула одна на все три части рамы, потому что элементы заведены
        обходом наружного контура: левая стойка снизу вверх, свод слева
        направо, правая стойка сверху вниз. Тогда (-dy, dx) всегда смотрит
        от здания: у левой стойки в минус x, у конька вверх, у правой
        стойки в плюс x. Закреплено тестом.
        """
        el = self.ss.element_map[element_id]
        dx = el.vertex_2.x - el.vertex_1.x
        dy = el.vertex_2.y - el.vertex_1.y
        return -dy / el.l, dx / el.l

    def add(self, element_id: int, qx: float = 0.0, qy: float = 0.0) -> None:
        """Накопить погонную нагрузку на элемент, кН/м его длины."""
        self.qx[element_id] = self.qx.get(element_id, 0.0) + qx
        self.qy[element_id] = self.qy.get(element_id, 0.0) + qy

    def commit(self) -> None:
        """Передать накопленные нагрузки в anastruct — по одному вызову.

        ГРАБЛЯ, стоившая неверного первого прогона. `q_load` НЕ складывает
        нагрузки: повторный вызов на тот же элемент затирает предыдущий
        ЦЕЛИКОМ, причём независимо от направления. Проверено:

            q_load(-10, direction="y"); q_load(-10, direction="y") -> V = 40,
                а не 80, то есть второй вызов заменил первый;
            q_load(-10, direction="y"); q_load(+3, direction="x")  -> V = 0,
                то есть горизонтальный вызов стёр вертикальную нагрузку.

        Наивная сборка «постоянная, потом снег, потом ветер» тремя
        вызовами оставляет в схеме ТОЛЬКО ветер, и рама молча считается
        по одному последнему загружению. Поэтому обе проекции копятся
        здесь и уходят одним вызовом: q = qy при direction="y", q_perp =
        qx. Проверено, что q и q_perp дают именно глобальные y и x, по
        длине элемента, на любой ориентации элемента включая вертикальную.
        """
        for eid in set(self.qx) | set(self.qy):
            qx = self.qx.get(eid, 0.0)
            qy = self.qy.get(eid, 0.0)
            if qx or qy:
                self.ss.q_load(q=qy, element_id=eid, direction="y", q_perp=qx)


def build(project: loads.Project, sections: Sections,
          n_arch: int = 24, n_column: int = 4,
          with_tie: bool = True) -> Frame:
    """Собрать раму: стойки, арка, затяжка.

    `with_tie=False` собирает ту же раму без затяжки — для случая, когда
    затяжка провисает (см. `run_case`).
    """
    p, s = project, sections
    g = p.geometry
    ss = SystemElements(EA=s.arch_EA, EI=s.arch_EI)

    def arc_y(x: float) -> float:
        """Отметка оси свода над уровнем земли."""
        return p.wall_h + math.sqrt(g.radius ** 2 - (x - g.span / 2) ** 2) \
            - (g.radius - g.rise)

    # левая стойка снизу вверх
    left = []
    for i in range(n_column):
        y1, y2 = p.wall_h * i / n_column, p.wall_h * (i + 1) / n_column
        left.append(ss.add_element([[0.0, y1], [0.0, y2]],
                                   EA=s.column_EA, EI=s.column_EI))
    node_left = ss.find_node_id([0.0, p.wall_h])

    # арка слева направо
    arch = []
    for i in range(n_arch):
        x1, x2 = g.span * i / n_arch, g.span * (i + 1) / n_arch
        arch.append(ss.add_element([[x1, arc_y(x1)], [x2, arc_y(x2)]],
                                   EA=s.arch_EA, EI=s.arch_EI))
    node_right = ss.find_node_id([g.span, p.wall_h])

    # правая стойка сверху вниз
    right = []
    for i in range(n_column):
        y1 = p.wall_h * (n_column - i) / n_column
        y2 = p.wall_h * (n_column - i - 1) / n_column
        right.append(ss.add_element([[g.span, y1], [g.span, y2]],
                                    EA=s.column_EA, EI=s.column_EI))

    # затяжка — только осевая жёсткость
    tie = (ss.add_truss_element([[0.0, p.wall_h], [g.span, p.wall_h]],
                                EA=s.tie_EA) if with_tie else None)

    ss.add_support_fixed(ss.find_node_id([0.0, 0.0]))
    ss.add_support_fixed(ss.find_node_id([g.span, 0.0]))
    # арка примыкает к оголовкам стоек шарнирно
    ss.add_internal_hinge(node_left)
    ss.add_internal_hinge(node_right)

    return Frame(ss=ss, project=p, sections=s,
                 arch_elements=tuple(arch), arch_x=(0.0, g.span),
                 left_column=tuple(left), right_column=tuple(right),
                 tie=tie, node_left_spring=node_left,
                 node_right_spring=node_right)


# --------------------------------------------------------------------------
# Приложение нагрузок
# --------------------------------------------------------------------------


def add_vertical(frame: Frame, q_at, factor: float = 1.0) -> None:
    """Вертикальная нагрузка на горизонтальную проекцию свода.

    `q_at(x)` — погонная нагрузка, кН/м ПРОЕКЦИИ. Поэлементно берётся
    q*cos(alpha): anastruct прикладывает q по длине элемента, и без этого
    множителя дуга 13,9 м при пролёте 12 м получила бы перегруз 16 %.
    """
    for eid in frame.arch_elements:
        el = frame.ss.element_map[eid]
        xm = (el.vertex_1.x + el.vertex_2.x) / 2
        frame.add(eid, qy=-q_at(xm) * factor * frame.arch_cos(eid))


def add_wind(frame: Frame, wind: loads.WindLoad, ce1_variant: int = 0,
             factor: float = 1.0, design: bool = True) -> None:
    """Ветровое давление, нормальное к поверхности свода и стен.

    По СП знак «плюс» у ce означает давление НА поверхность, «минус» —
    отсос от неё. Значит погонная нагрузка на элемент равна -w*bay*n, где
    n — внешняя нормаль: при w > 0 сила направлена против нормали, внутрь.
    Раскладка по глобальным осям делается здесь, а не режимом
    `direction="element"`, чтобы знак был выписан явно и проверялся.
    """
    p = frame.project
    x1, x2 = wind_zone_bounds(p.geometry)
    ce1_zones = [z for z in wind.zones
                 if z.name.startswith("свод, наветренная")]
    zone_mid = wind.zone("свод, средняя часть")
    zone_lee = wind.zone("свод, подветренная часть")
    zone_ce1 = ce1_zones[min(ce1_variant, len(ce1_zones) - 1)]

    def push(eid: int, zone: loads.WindZone) -> None:
        nx, ny = frame.outward_normal(eid)
        w = zone.w_design if design else zone.w_norm
        q = w * p.bay * factor
        frame.add(eid, qx=-q * nx, qy=-q * ny)

    for eid in frame.arch_elements:
        el = frame.ss.element_map[eid]
        xm = (el.vertex_1.x + el.vertex_2.x) / 2
        z = zone_ce1 if xm < x1 else (zone_lee if xm > x2 else zone_mid)
        push(eid, z)

    for eids, zone in ((frame.left_column, wind.zone("стена наветренная")),
                       (frame.right_column, wind.zone("стена подветренная"))):
        for eid in eids:
            push(eid, zone)


# --------------------------------------------------------------------------
# Результаты
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    """Усилия в раме от одного загружения или сочетания."""

    name: str
    thrust: float          # горизонтальная реакция в базе стойки, кН
    reaction_v: float      # вертикальная реакция в базе, кН
    tie_force: float       # усилие в затяжке, кН (растяжение > 0)
    arch_n_min: float      # наибольшее сжатие в арке (отрицательное), кН
    arch_m_max: float      # наибольший по модулю момент в арке, кН*м
    arch_q_max: float      # наибольшая по модулю поперечная сила в арке, кН
    column_m_base: float   # момент в базе стойки, кН*м
    deflection: float      # наибольший вертикальный прогиб, м
    tie_slack: bool = False   # затяжка выключена как провисшая
    limit_state: int = 1      # группа предельных состояний сочетания


def solve(frame: Frame, name: str) -> Result:
    """Передать накопленные нагрузки, решить схему и снять усилия."""
    ss = frame.ss
    frame.commit()
    ss.solve()
    base_l = ss.find_node_id([0.0, 0.0])
    base_r = ss.find_node_id([frame.arch_x[1], 0.0])
    r_l = ss.get_node_results_system(node_id=base_l)
    r_r = ss.get_node_results_system(node_id=base_r)

    # anastruct отдаёт по элементу экстремумы Nmin/Nmax, Mmin/Mmax;
    # массивы N, M, Q заполняются только в подробном режиме и здесь None.
    arch = [ss.get_element_results(element_id=e) for e in frame.arch_elements]
    n_min = min(float(e["Nmin"]) for e in arch)
    m_max = max(max(abs(e["Mmax"]), abs(e["Mmin"])) for e in arch)
    q_max = max(max(abs(e["Qmax"]), abs(e["Qmin"])) for e in arch)

    cols = [ss.get_element_results(element_id=e)
            for e in frame.left_column + frame.right_column]
    m_col = max(max(abs(c["Mmax"]), abs(c["Mmin"])) for c in cols)

    # Знак N у anastruct: сжатие отрицательно, растяжение положительно.
    if frame.tie is None:
        tie_n = 0.0
    else:
        tie_n = float(ss.get_element_results(element_id=frame.tie)["Nmin"])

    uy = max(abs(d["uy"]) for d in ss.get_node_displacements())

    return Result(name=name,
                  thrust=abs(r_l["Fx"]),
                  reaction_v=abs(r_l["Fy"]) + abs(r_r["Fy"]),
                  tie_force=tie_n,
                  arch_n_min=n_min,
                  arch_m_max=m_max,
                  arch_q_max=q_max,
                  column_m_base=m_col,
                  deflection=uy)


def run_case(project: loads.Project, sections: Sections, *,
             dead: bool = False, snow: loads.SnowCase | None = None,
             wind: loads.WindLoad | None = None, ce1_variant: int = 0,
             dead_factor: float = 1.0, snow_factor: float = 1.0,
             wind_factor: float = 1.0, name: str = "",
             limit_state: int = 1) -> Result:
    """Собрать раму, приложить указанные загружения и решить.

    ЗАТЯЖКА РАБОТАЕТ ТОЛЬКО НА РАСТЯЖЕНИЕ. Круглый пруток Ø30 при длине
    12 м сжатие не воспринимает: гибкость около 1600, он просто провисает.
    Между тем при ветровом отсосе свод стремится подняться, пролёт
    укорачивается, и линейная модель даёт в затяжке сжатие. Оставить его
    нельзя: это занижает момент в стойках, поскольку несуществующая
    распорка снимает с них распор. Поэтому при отрицательном усилии схема
    пересобирается без затяжки, и распор целиком уходит на стойки.
    """
    # По II группе предельных состояний прогибы проверяются на
    # НОРМАТИВНЫЕ нагрузки: коэффициенты надёжности по нагрузке в неё не
    # входят. Перепутать легко, поэтому выбор источника величин сделан
    # здесь, а не оставлен вызывающему коду.
    design = limit_state == 1

    def assemble(with_tie: bool) -> Frame:
        f = build(project, sections, with_tie=with_tie)
        if dead:
            d = loads.dead_load(project)
            q = d.line_design if design else d.line_norm
            add_vertical(f, lambda _x: q, dead_factor)
        if snow is not None:
            gf = snow.gamma_f.value if design else 1.0
            add_vertical(f, snow.q_at, snow_factor * gf)
        if wind is not None:
            add_wind(f, wind, ce1_variant, wind_factor, design=design)
        return f

    result = solve(assemble(True), name)
    if result.tie_force < 0:
        result = replace(solve(assemble(False), name), tie_slack=True)
    # Группа предельных состояний едет в результат: по ней огибающая
    # усилий для проверок I группы отсекает сочетания на нормативных
    # нагрузках, которые считались ради прогибов.
    return replace(result, limit_state=limit_state)
