"""Сбор нагрузок по СП 20 из `объекты/<...>/входные.yaml`.

Модуль ничего не решает сам: он подставляет входные данные объекта в
зависимости из `angar.norms` и складывает результат вместе со ссылками на
пункты. Ни одного нормативного числа здесь не записано — если оно тут
появится, значит его забыли занести в `angar/data/`.

Две вещи, на которых легко ошибиться, и потому они разведены явно:

* **Поверхность против проекции.** Постоянная нагрузка собирается на 1 м2
  ПОВЕРХНОСТИ покрытия, снеговая по п. 10.1 — на ГОРИЗОНТАЛЬНУЮ ПРОЕКЦИЮ.
  Для дуги 13,9 м при пролёте 12 м коэффициент перехода 1,159, то есть
  ошибка в 16 %. Постоянная приводится к проекции умножением на S/l,
  снеговая не приводится.
* **Множителя 0,7 в снеге нет.** См. `norms.snow_s0`: он исчез из
  формулы (10.1) Изменением N 2 от 29.07.2019 вместе с пересмотром Sg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import norms


# --------------------------------------------------------------------------
# Входные данные объекта
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoofItem:
    """Позиция состава покрытия: нагрузка на 1 м2 поверхности, кПа."""

    name: str
    q: float
    kind: str
    estimate: bool = False


@dataclass(frozen=True)
class Project:
    """Разобранные `входные.yaml`. Единицы: метры, кН, кПа."""

    code: str
    title: str
    stage: str
    kc_class: str

    city: str
    station: str
    station_note: str
    wind_region: str
    terrain: str

    span: float
    length: float
    wall_h: float
    rise: float
    bay: float

    roof: tuple[RoofItem, ...]
    heated: bool
    sheltered: bool
    steel_grade: str

    @property
    def geometry(self) -> norms.VaultGeometry:
        return norms.VaultGeometry(span=self.span, rise=self.rise)

    @property
    def f_over_l(self) -> float:
        return self.rise / self.span

    @property
    def h1_over_l(self) -> float:
        return self.wall_h / self.span

    @property
    def arc_length(self) -> float:
        """Длина дуги оси свода, м."""
        g = self.geometry
        return 2 * g.radius * math.radians(g.alpha_max)

    @property
    def arc_factor(self) -> float:
        """Переход «поверхность -> горизонтальная проекция», S/l."""
        return self.arc_length / self.span

    @property
    def wind_reference_height(self) -> float:
        """h = h1 + 0,7f по п. В.1.3 СП 20."""
        return norms.vault_reference_height(self.wall_h, self.rise)


def read_input(path: str | Path) -> Project:
    """Прочитать `входные.yaml` объекта."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    obj, site = data["объект"], data["площадка"]
    geom, roof = data["геометрия"], data["покрытие"]
    return Project(
        code=obj["шифр"],
        title=obj["название"],
        stage=obj["стадия"],
        kc_class=obj["класс_сооружения"],
        city=site["город"],
        station=site["метеостанция"],
        station_note=site.get("метеостанция_обоснование", "").strip(),
        wind_region=site["ветровой_район"],
        terrain=site["тип_местности"],
        span=float(geom["пролёт"]),
        length=float(geom["длина"]),
        wall_h=float(geom["высота_стены"]),
        rise=float(geom["стрела"]),
        bay=float(geom["шаг_рам"]),
        roof=tuple(RoofItem(name=i["элемент"], q=float(i["q"]),
                            kind=i["вид"], estimate=bool(i.get("оценка", False)))
                   for i in roof["состав"]),
        heated=bool(roof["отапливаемое"]),
        sheltered=bool(roof["защищено_от_ветра"]),
        steel_grade=data["сталь"]["марка"],
    )


# --------------------------------------------------------------------------
# Постоянные нагрузки
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DeadLoad:
    """Постоянная нагрузка. Индексы: surface — на поверхность, proj — на
    горизонтальную проекцию; line — погонная на раму, кН/м."""

    items: tuple[tuple[RoofItem, norms.NormValue], ...]
    q_norm_surface: float
    q_design_surface: float
    q_norm_proj: float
    q_design_proj: float
    line_norm: float
    line_design: float
    estimated: tuple[str, ...]

    @property
    def has_estimates(self) -> bool:
        return bool(self.estimated)


def dead_load(p: Project) -> DeadLoad:
    """Собрать постоянную нагрузку по составу покрытия и табл. 7.1."""
    items = tuple((it, norms.gamma_f_dead(it.kind)) for it in p.roof)
    q_norm = sum(it.q for it, _ in items)
    q_design = sum(it.q * g.value for it, g in items)
    k = p.arc_factor
    return DeadLoad(
        items=items,
        q_norm_surface=q_norm,
        q_design_surface=q_design,
        q_norm_proj=q_norm * k,
        q_design_proj=q_design * k,
        line_norm=q_norm * k * p.bay,
        line_design=q_design * k * p.bay,
        estimated=tuple(it.name for it, _ in items if it.estimate),
    )


# --------------------------------------------------------------------------
# Снеговые нагрузки. СП 20, п. 10.1 и приложение Б, п. Б.2.
# --------------------------------------------------------------------------
#
# Рисунок Б.2 задаёт два варианта загружения:
#   вариант 1 — mu_1 = cos(1,5*alpha) в каждой точке покрытия;
#   вариант 2 — mu_2 на одной половине пролёта и 0,5*mu_2 на другой,
#               с узлами A (alpha = 30 град), B (alpha = 60 град) и C
#               (крайнее сечение) и линейной интерполяцией между ними.
# Множитель 0,5 подписан прямо на эпюре варианта 2 и в тексте п. Б.2 не
# упоминается — он прочитан с рисунка (с. 43).

HALF_FACTOR_LEEWARD = 0.5
FIGURE_B2_SOURCE = "СП 20.13330.2016 (Изм. 1-6), прил. Б, п. Б.2, рис. Б.2, с. 43"


@dataclass(frozen=True)
class SnowCase:
    """Одно снеговое загружение: эпюра q(x) на горизонтальную проекцию."""

    name: str
    description: str
    sg: norms.NormValue
    ce: norms.NormValue
    ct: norms.NormValue
    nodes: tuple[tuple[float, float], ...]     # (x от левой пяты, м; q, кН/м)
    gamma_f: norms.NormValue = field(
        default_factory=lambda: norms.GAMMA_F_SNOW)
    sources: tuple[str, ...] = ()

    def q_at(self, x: float) -> float:
        """Нормативная погонная нагрузка в точке x, кН/м."""
        return norms._interp(list(self.nodes), x)

    @property
    def resultant_norm(self) -> float:
        """Равнодействующая нормативной нагрузки, кН (трапеции по узлам)."""
        return sum((q1 + q2) / 2 * (x2 - x1)
                   for (x1, q1), (x2, q2) in zip(self.nodes, self.nodes[1:]))

    @property
    def resultant_design(self) -> float:
        return self.resultant_norm * self.gamma_f.value


def _snow_common(p: Project) -> tuple[norms.NormValue, norms.NormValue,
                                      norms.NormValue]:
    sg = norms.snow_ground(city=p.city)
    station = norms.climate_station(p.station)
    ce = norms.snow_ce(
        slope_deg=p.geometry.alpha_max,
        rise_ratio=p.f_over_l,
        lc=norms.characteristic_size(b=min(p.span, p.length),
                                     lmax=max(p.span, p.length)),
        terrain=p.terrain,
        t_jan=float(station["t_jan_mean"]),
        v_wind=float(station["v_wind_cold"]),
        height=p.wind_reference_height,
        protected=p.sheltered,
    )
    ct = norms.snow_ct(high_heat_transfer=p.heated)
    return sg, ce, ct


def snow_cases(p: Project, points: int = 25) -> list[SnowCase]:
    """Загружения С1 (вариант 1) и С2 (вариант 2) по рисунку Б.2."""
    sg, ce, ct = _snow_common(p)
    g = p.geometry
    # У эпюры варианта 2 излом в узловых точках A, B, C рисунка Б.2, и
    # равномерная сетка его срезает: для арки 12 м вершина при alpha = 30
    # град попадает на x = 2,25 м, то есть между узлами шага 0,5 м. Поэтому
    # координаты узлов добавляются в выборку вместе с их зеркалами.
    kinks = {x for x, _ in norms.mu2_circular_nodes(g)}
    kinks |= {p.span - x for x in kinks}
    xs = sorted({p.span * i / (points - 1) for i in range(points)} | kinks)

    def line(mu: float) -> float:
        return norms.snow_s0(sg.value, mu, ce.value, ct.value).value * p.bay

    c1 = tuple((x, line(norms.mu1(g.alpha_at(x)))) for x in xs)

    # Вариант 2: полная эпюра слева, половинная справа. Середина пролёта
    # входит в обе half-эпюры, но mu_2 там равен нулю, так что разрыва нет.
    def mu2_side(x: float) -> float:
        mu = norms.mu2_at(g, x)
        return mu if x <= p.span / 2 else HALF_FACTOR_LEEWARD * mu

    c2 = tuple((x, line(mu2_side(x))) for x in xs)

    src = (sg.source, ce.source, ct.source, norms.SNOW_S0_SOURCE,
           FIGURE_B2_SOURCE)
    return [
        SnowCase("С1", "Вариант 1 по рис. Б.2: mu_1 = cos(1,5*alpha)",
                 sg, ce, ct, c1, sources=src),
        SnowCase("С2",
                 "Вариант 2 по рис. Б.2: mu_2 слева, 0,5*mu_2 справа",
                 sg, ce, ct, c2, sources=src),
    ]


# --------------------------------------------------------------------------
# Ветровая нагрузка. СП 20, раздел 11 и приложение В.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WindZone:
    """Участок поверхности с постоянным аэродинамическим коэффициентом.

    Давление положительное — на поверхность, отрицательное — отсос.
    Значения нормальны к поверхности, кПа.
    """

    name: str
    ce: norms.NormValue
    wm: float          # средняя составляющая, кПа
    wg: float          # пульсационная составляющая, кПа
    w_norm: float      # полная нормативная, кПа
    w_design: float    # расчётная, кПа


@dataclass(frozen=True)
class WindLoad:
    ze: float
    k: norms.NormValue
    zeta: norms.NormValue
    nu: norms.NormValue
    w0: norms.NormValue
    zones: tuple[WindZone, ...]

    def zone(self, name: str) -> WindZone:
        for z in self.zones:
            if z.name == name:
                return z
        raise KeyError(name)


def wind_load(p: Project) -> WindLoad:
    """Ветровая нагрузка на поперечную раму: свод по рис. В.5, стены по В.2.

    Пульсационная составляющая берётся по формуле (11.5) wg = wm*zeta*nu,
    то есть в предположении f1 > f_lim (п. 11.1.8, подпункт «а»). Для
    лёгкого стального каркаса это ожидаемо, но частота здесь НЕ считается:
    проверка f1 > f_lim остаётся за динамическим расчётом.
    """
    h = p.wind_reference_height
    # ветер поперёк пролёта: перпендикулярный размер здания — его длина
    ze = norms.equivalent_height(z=h, h=h, d=p.length)
    w0 = norms.wind_pressure(p.wind_region)
    k = norms.wind_k(ze, p.terrain)
    zeta = norms.wind_zeta(ze, p.terrain)
    nu = norms.wind_nu(rho=p.length, chi=h)

    def make(name: str, ce: norms.NormValue) -> WindZone:
        wm = w0.value * k.value * ce.value
        wg = wm * zeta.value * nu.value
        w = wm + wg
        return WindZone(name, ce, wm, wg, w, w * norms.GAMMA_F_WIND.value)

    zones = [make("стена наветренная", norms.aero_wall_ce("D")),
             make("стена подветренная", norms.aero_wall_ce("E"))]
    ce1 = norms.aero_vault_ce1(p.f_over_l, p.h1_over_l)
    for i, ce in enumerate(ce1, 1):
        # рисунок В.5 в зоне 0,2 <= f/l <= 0,3 даёт два значения ce1 разного
        # знака, и оба идут в расчёт как самостоятельные загружения
        suffix = f", вариант {i}" if len(ce1) > 1 else ""
        zones.append(make(f"свод, наветренная четверть{suffix}", ce))
    zones.append(make("свод, средняя часть", norms.aero_vault_ce2(p.f_over_l)))
    zones.append(make("свод, подветренная часть", norms.CE3_VAULT))
    return WindLoad(ze, k, zeta, nu, w0, tuple(zones))


# --------------------------------------------------------------------------
# Расчётные сочетания. СП 20, п. 6.2-6.4.
# --------------------------------------------------------------------------
#
# Снег и ветер по п. 6.6, подпункт «а», — каждая своя кратковременная
# нагрузка. Значит в сочетании, где они действуют вместе, основная берётся
# с psi_t1 = 1,0, вторая с psi_t2 = 0,9. Какая из них основная, заранее не
# известно, поэтому рассматриваются оба порядка.


@dataclass(frozen=True)
class Combination:
    """Одно РСН: множители при загружениях по их именам."""

    name: str
    purpose: str
    terms: tuple[tuple[str, float], ...]
    limit_state: int = 1
    source: str = ""


def combinations() -> list[Combination]:
    """Основные сочетания для плоской рамы ангара."""
    g_up = norms.GAMMA_F_DEAD_FAVOURABLE.value
    psi1 = norms.psi_short(1).value
    psi2 = norms.psi_short(2).value
    src = norms.PSI_SHORT_SOURCE
    return [
        Combination("РСН-1", "Максимальные N, распор, реакция на фундамент",
                    (("G", 1.0), ("С1", psi1)), 1, src),
        Combination("РСН-2", "Момент от одностороннего снега",
                    (("G", 1.0), ("С2", psi1)), 1, src),
        Combination("РСН-3", "Снег основной, ветер второй",
                    (("G", 1.0), ("С1", psi1), ("W", psi2)), 1, src),
        Combination("РСН-4", "Ветер основной, снег второй",
                    (("G", 1.0), ("W", psi1), ("С1", psi2)), 1, src),
        Combination("РСН-5",
                    "Отрыв покрытия и подошвы: постоянная в разгрузку",
                    (("G", g_up), ("W", psi1)), 1,
                    norms.GAMMA_F_DEAD_FAVOURABLE.source),
        Combination("РСН-6", "Прогибы, нормативные нагрузки",
                    (("G", 1.0), ("С1", psi1)), 2, src),
    ]
