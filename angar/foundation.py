"""Фундаменты: ориентировочные размеры подошвы по СП 22.13330.2016.

ГЛАВНАЯ ОГОВОРКА, И ОНА НЕ ФОРМАЛЬНАЯ. Без инженерно-геологических
изысканий расчётное сопротивление грунта неизвестно. Прил. Б СП 22 даёт
условные `R0` — и п. Б.1 прямо ограничивает их назначение:
«предназначены для ПРЕДВАРИТЕЛЬНОГО определения размеров фундаментов».
Поэтому `R0` приходит из `входные.yaml` как решение инженера вместе с
описанием грунта, а результат помечается `[Не проверено]`: это прикидка
объёмов, а не проект фундамента.

Что считается:

* `R` по формулам (Б.1)/(Б.2) — пересчёт `R0` с ширины 1 м и глубины 2 м
  на фактические `b` и `d`;
* среднее давление под подошвой `p = N/A <= R` (п. 5.6.7);
* краевое давление `p_max <= 1,2R` (п. 5.6.26);
* относительный эксцентриситет: при `e > l/6` подошва отрывается от
  грунта (п. 5.6.27), и для постоянных сооружений это отдельное решение.

НАГРУЗКИ ЗДЕСЬ НОРМАТИВНЫЕ. П. 5.6.26 говорит «при нагрузках,
принимаемых для расчёта оснований по деформациям», то есть по второй
группе предельных состояний, без коэффициентов надёжности по нагрузке.
Подставить сюда расчётные усилия — завысить фундамент примерно на треть.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import frame as frame_mod
from . import loads, norms

SOURCE_R = ("СП 22.13330.2016, прил. Б, п. Б.3, формулы (Б.1) и (Б.2) — "
            "пересчёт условного R0 на фактические b и d")
SOURCE_EDGE = "СП 22.13330.2016, п. 5.6.26 — краевое давление не более 1,2R"
SOURCE_UPLIFT = ("СП 22.13330.2016, п. 5.6.27 — при относительном "
                 "эксцентриситете свыше 1/6 подошва отрывается от грунта")
CONCRETE_DENSITY = 25.0     # кН/м3, железобетон; СП 20, прил. А


def soil_resistance(r0: float, b: float, d: float, *, soil: str,
                    gamma_soil: float = 18.0) -> norms.NormValue:
    """Расчётное сопротивление R по (Б.1)/(Б.2), кПа.

    `r0` относится к фундаменту шириной b0 = 1 м и глубиной d0 = 2 м
    (п. Б.3). Коэффициенты k1 и k2 зависят от грунта: k1 = 0,125 для
    крупнообломочных и песчаных кроме пылеватых, 0,05 для пылеватых
    песков, супесей, суглинков и глин; k2 = 0,25 / 0,2 / 0,15
    соответственно.
    """
    coarse = {"песок", "крупнообломочный"}
    fine = {"супесь", "суглинок"}
    if soil in coarse:
        k1, k2 = 0.125, 0.25
    elif soil in fine:
        k1, k2 = 0.05, 0.2
    elif soil == "глина":
        k1, k2 = 0.05, 0.15
    else:
        raise norms.OutOfScope(
            f"грунт «{soil}» не сопоставлен коэффициентам k1, k2 "
            f"(п. Б.3); известны: песок, крупнообломочный, супесь, "
            f"суглинок, глина")

    b0, d0 = 1.0, 2.0
    if d < d0:
        r = r0 * (1 + k1 * (b - b0) / b0) * (d + d0) / (2 * d0)
    else:
        r = r0 * (1 + k1 * (b - b0) / b0) + k2 * gamma_soil * (d - d0)
    return norms.NormValue(r, SOURCE_R)


@dataclass(frozen=True)
class FootingCheck:
    """Отдельно стоящий фундамент под стойку: размеры и давления."""

    combination: str
    width: float             # b, м (поперёк здания — вдоль момента)
    length: float            # l, м
    depth: float             # d, глубина заложения, м
    n: float                 # вертикальная нагрузка на подошву, кН
    m: float                 # момент на уровне подошвы, кН*м
    eccentricity: float      # e = M/N, м
    p_mean: float            # среднее давление, кПа
    p_max: float             # краевое, кПа
    r: float                 # расчётное сопротивление, кПа
    uplift: bool             # e > b/6 — краевой отрыв

    @property
    def area(self) -> float:
        return self.width * self.length

    @property
    def ok(self) -> bool:
        return (self.p_mean <= self.r and self.p_max <= 1.2 * self.r
                and not self.uplift)


def check_footing(project: loads.Project, result: frame_mod.Result, *,
                  width: float, length: float, depth: float, r0: float,
                  soil: str, gamma_soil: float = 18.0) -> FootingCheck:
    """Проверить подошву под одну стойку для одного сочетания.

    Момент на уровне подошвы складывается из момента в базе стойки и
    момента от распора на плече глубины заложения: горизонтальная сила
    приложена наверху фундамента, а проверяется его подошва.
    """
    r = soil_resistance(r0, width, depth, soil=soil,
                        gamma_soil=gamma_soil).value

    # вертикальная: реакция на одну стойку плюс вес фундамента и грунта
    own = width * length * depth * CONCRETE_DENSITY * 0.35
    soil_above = width * length * depth * gamma_soil * 0.65
    n = result.reaction_v / 2 + own + soil_above
    m = abs(result.column_m_base) + abs(result.thrust) * depth

    e = m / n if n else math.inf
    p_mean = n / (width * length)
    p_max = p_mean + m / (length * width ** 2 / 6)
    return FootingCheck(
        combination=result.name, width=width, length=length, depth=depth,
        n=n, m=m, eccentricity=e, p_mean=p_mean, p_max=p_max, r=r,
        uplift=e > width / 6)


def pick_footing(project: loads.Project, results: list[frame_mod.Result], *,
                 r0: float, soil: str, depth: float,
                 gamma_soil: float = 18.0,
                 step: float = 0.1) -> tuple[FootingCheck, list[FootingCheck]]:
    """Подобрать квадратную подошву перебором по всем сочетаниям.

    Возвращает (определяющая проверка, все проверки при подобранном
    размере). Размер наращивается шагом `step`, пока не пройдут ВСЕ
    сочетания: определяющим для фундамента обычно оказывается не то же
    сочетание, что для стойки.
    """
    size = 0.6
    while size <= 6.0:
        checks = [check_footing(project, r, width=size, length=size,
                                depth=depth, r0=r0, soil=soil,
                                gamma_soil=gamma_soil)
                  for r in results if r.limit_state == 2]
        if checks and all(c.ok for c in checks):
            worst = max(checks, key=lambda c: c.p_max / c.r)
            return worst, checks
        size = round(size + step, 3)
    raise norms.OutOfScope(
        f"подошва свыше 6 м при R0 = {r0:g} кПа — либо грунт слабее, чем "
        f"принято, либо схема требует другого типа фундамента")
