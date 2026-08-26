"""Спецификация и погонная масса каркаса.

Итерация собственного веса: во `входные.yaml` вес фермы, прогонов и
связей помечен `оценка: true` и составляет большую часть постоянной
нагрузки. Пока масса не считается, движок не видит, что оценка врёт.
Комментарий во входных данных требует новой итерации при расхождении
больше 10 % — проверка реализована явно, с сообщением, а не молча.

Что входит в массу каркаса:

* фермы арок (пояс + решётка, приведённая дуга) — из подобранного
  сортамента, фактическая;
* колонны (стойки) — из подобранного сортамента, фактическая;
* затяжка — круглый пруток, масса по геометрии круга и 7850 кг/м3;
* прогоны и связи — остаются по оценке проектировщика: их шаг и
  сечение движок не подбирает (см. этап 4), выдумывать сортамент
  вместо инженера нельзя.

Единицы: массы в кг на одну раму / на всё здание, нагрузки в кПа.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import loads, norms
from .frame import Sections

STEEL_DENSITY_KG_M3 = 7850.0     # ГОСТ 27772; та же величина, что в
                                 # контрольной формуле сортамента m = A * 0,785


@dataclass(frozen=True)
class FrameMass:
    """Масса одной поперечной рамы, кг."""

    chords: float          # оба пояса арки
    lattice: float         # решётка
    columns: float         # обе стойки
    tie: float             # затяжка

    @property
    def total(self) -> float:
        return self.chords + self.lattice + self.columns + self.tie


@dataclass(frozen=True)
class MassReport:
    """Сводка масс и сопоставление оценки с фактом."""

    frame_mass: FrameMass
    frames: int                       # число рам по длине здания
    total_kg: float                   # весь каркас без прогонов и связей
    kg_per_m2_projected: float        # фактический вес, отнесённый к проекции
    estimate_kg_per_m2_surface: float # оценка из входные.yaml (позиции «оценка»)
    deviation: float                  # (факт - оценка_на_проекции)/оценка
    allowance: float = 1.0            # надбавка на узлы, решение инженера
    unverified: tuple[str, ...] = ()  # позиции, которые движок не считает
    purlins_kg: float = 0.0           # прогоны по всему покрытию
    rails_kg: float = 0.0             # стеновой фахверк по периметру
    braces_kg: float = 0.0            # связевые блоки под ветер с торца

    @property
    def within_tolerance(self) -> bool:
        """Допуск итерации собственного веса: 10 %."""
        return abs(self.deviation) <= 0.10


def _tie_mass_per_m(diameter_m: float) -> float:
    """Погонная масса круглого прутка, кг/м: pi*d^2/4 * ro."""
    return math.pi * diameter_m ** 2 / 4 * STEEL_DENSITY_KG_M3


def frame_mass(project: loads.Project, s: Sections) -> FrameMass:
    """Масса одной рамы по фактическому сортаменту.

    Геометрия — по чертежу (`drawings.arch_truss`): пояса ДВА (верхний
    и нижний по дуге), раскосы идут ЗИГЗАГОМ узел-в-узел на полную
    панель, то есть горизонтальный шаг раскоса равен d_panel, а его
    число — числу панелей. Ранняя версия считала один пояс и
    полупанель — масса фермы занижалась в 1,8 раза.
    """
    arc = project.arc_length
    chords = 2 * arc * s.chord.mass      # верхний + нижний пояс по дуге
    d_panel = arc / s.n_panel
    l_diag = math.hypot(s.truss_h, d_panel)   # зигзаг: полная панель
    lattice = s.n_panel * l_diag * s.lattice.mass
    columns = 2 * project.wall_h * s.column.mass
    tie = project.span * _tie_mass_per_m(s.tie_diameter)
    return FrameMass(chords=chords, lattice=lattice,
                     columns=columns, tie=tie)


def report(project: loads.Project, dead: loads.DeadLoad,
           s: Sections, secondary=None, bracing=None) -> MassReport:
    """Фактическая масса против оценки из состава покрытия.

    СРАВНИВАТЬ НАДО ОДИНАКОВОЕ. Движок считает голый погонаж профилей,
    а оценка проектировщика включает узлы, фасонки, фланцы, метизы и
    огрунтовку. Пока эта разница не выписана явно, расхождение равно
    величине надбавки, и итерация не сходится НИКОГДА — сигнал
    «требуется новая итерация» горит постоянно и перестаёт быть
    сигналом. Поэтому факт домножается на `project.fabrication_allowance`
    (ключ `надбавка_на_узлы` во `входные.yaml`, по умолчанию 1,0):
    нормы такой величины не дают, это решение инженера.

    Оценка задана НА ПОВЕРХНОСТИ (кПа поверхности) и приводится к
    проекции тем же переходом S/l, что и в `loads.dead_load`.
    """
    fm = frame_mass(project, s)
    frames = int(round(project.length / project.bay)) + 1   # крайние рамы обе
    total = fm.total * frames
    area_proj = project.span * project.length

    # Вторичные элементы, если они посчитаны: прогоны по дуге и фахверк по
    # периметру стен. Фахверк В СОСТАВ ПОКРЫТИЯ НЕ ВХОДИТ — он висит на
    # стойках и в постоянную нагрузку покрытия не попадает; в общую массу
    # каркаса попадает.
    purlins_kg = rails_kg = braces_kg = 0.0
    if secondary is not None:
        purlins_kg = (project.n_purlin * project.length
                      * secondary.purlin.mass_per_m)
        rails_kg = (project.n_wall_rail * 2 * (project.span + project.length)
                    * secondary.rail.profile.mass)
        total += purlins_kg + rails_kg
    if bracing is not None:
        braces_kg = bracing.mass_kg
        total += braces_kg

    allowance = project.fabrication_allowance
    truss_fact_kg = (fm.chords + fm.lattice) * frames * allowance
    truss_est = next((it for it in project.roof
                      if it.estimate and "ерм" in it.name), None)
    if truss_est is not None:
        est_total = truss_est.q * project.arc_factor * area_proj * 1000.0 / 9.81
        # кПа*м2 = кН; в кг через g = 9,81 м/с2 (ГОСТ 27772, плотность уже
        # учтена в сортаменте, здесь перевод силы в массу)
        deviation = (truss_fact_kg - est_total) / est_total
        est_surface_q = truss_est.q
    else:
        deviation = math.nan
        est_surface_q = math.nan

    # Позиции состава, которые остаются оценкой: движок их не подбирает
    # (прогоны, связи — этап 4). Это не «расхождение», а непроверенное
    # число, и путать эти два состояния нельзя.
    counted = {truss_est.name} if truss_est is not None else set()
    if secondary is not None:
        counted |= {it.name for it in project.roof if "рогон" in it.name}
    unverified = tuple(it.name for it in project.roof
                       if it.estimate and it.name not in counted)
    return MassReport(frame_mass=fm, frames=frames, total_kg=total,
                      kg_per_m2_projected=(fm.chords + fm.lattice + fm.tie)
                      / area_proj,
                      estimate_kg_per_m2_surface=est_surface_q,
                      deviation=deviation,
                      allowance=allowance,
                      unverified=unverified,
                      purlins_kg=purlins_kg, rails_kg=rails_kg,
                      braces_kg=braces_kg)


def check_self_weight_iteration(mr: MassReport) -> str | None:
    """Сообщение о необходимости новой итерации веса, None — допуск выполнен.

    Расхождение больше 10 % означает новую итерацию: заменить оценку
    фактическим весом во входных данных и повторить прогон. Речь только
    о позиции «ферма» — единственной, которую движок подбирает. Про
    остальные оценки говорит `unverified_note`, и это другое состояние.
    """
    if mr.within_tolerance:
        return None
    sign = "тяжелее" if mr.deviation > 0 else "легче"
    fact = (mr.frame_mass.chords + mr.frame_mass.lattice) * mr.allowance
    return (
        f"ИТЕРАЦИЯ СОБСТВЕННОГО ВЕСА: фактическая масса фермы "
        f"{fact:.0f} кг на раму (погонаж с надбавкой {mr.allowance:.2f}) "
        f"на {abs(mr.deviation) * 100:.1f} % {sign} оценки "
        f"{mr.estimate_kg_per_m2_surface:.3f} кПа поверхности. "
        f"Расхождение больше 10 % — требуется новая итерация: внести "
        f"фактический вес в состав покрытия во входные.yaml и пересчитать."
    )


def unverified_note(mr: MassReport) -> str | None:
    """Позиции состава покрытия, которые движок не считает, — None, если нет.

    Отдельно от итерации собственного веса намеренно: сошедшаяся
    итерация по ферме НЕ означает, что постоянная нагрузка подтверждена.
    Прогоны и связи на объекте Челнов вместе тяжелее фермы в несколько
    раз, и пока их считает не движок, вся постоянная остаётся оценкой.
    """
    if not mr.unverified:
        return None
    return (
        f"[Не проверено] движком: {', '.join(mr.unverified)}. "
        f"Эти позиции остаются оценкой проектировщика — движок их не "
        f"подбирает. Постоянная нагрузка подтверждена частично."
    )

