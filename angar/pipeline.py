"""Прогон всех РСН: собрать результаты по списку сочетаний.

Обвязка над `run_case`: для каждого сочетания подставляются нужные
загружения и множители, результаты собираются в список. Это вход
`sections.py` — подбор сечений идёт по полному набору РСН, а не по
одному «самому тяжёлому на глаз».

ГРАБЛЯ, стоившая недействительного подбора. Имена загружений здесь
разбираются, а не угадываются: первая версия искала в сочетании только
`С1`, и РСН-2 — та самая, ради которой односторонний снег `С2` вообще
считается, — молча уходила в решение с одной постоянной нагрузкой.
Список результатов при этом полон, имена РСН на месте, тесты зелёные, а
момент в арке занижен на 20 % и поперечная сила на 34 %. Поэтому
неизвестное имя загружения теперь роняет прогон, а не пропускается.
"""

from __future__ import annotations

import dataclasses

from . import loads
from .frame import Result, run_case


def run_all(project: loads.Project, sections) -> list[Result]:
    """Прогнать все РСН из `loads.combinations()` и вернуть результаты.

    РСН-6 (прогибы) считается по II группе: нормативные нагрузки, снег
    с коэффициентом 0,5 по табл. Д.1 СП 20 — множитель уже в сочетании.
    """
    snow_cases = {c.name: c for c in loads.snow_cases(project)}
    wind = loads.wind_load(project)
    out: list[Result] = []
    for comb in loads.combinations():
        dead_factor = 0.0
        wind_factor = 0.0
        snow = None
        snow_factor = 0.0
        for name, factor in comb.terms:
            if name == "G":
                dead_factor = factor
            elif name == "W":
                wind_factor = factor
            elif name in snow_cases:
                if snow is not None:
                    raise ValueError(
                        f"{comb.name}: два снеговых загружения в одном "
                        f"сочетании ({snow.name} и {name}) — схема "
                        f"принимает только одно")
                snow, snow_factor = snow_cases[name], factor
            else:
                raise ValueError(
                    f"{comb.name}: загружение «{name}» не собрано; "
                    f"известны G, W, {', '.join(sorted(snow_cases))}")

        result = run_case(
            project, sections,
            dead=dead_factor != 0.0,
            dead_factor=dead_factor,
            snow=snow if snow_factor else None,
            snow_factor=snow_factor,
            wind=wind if wind_factor else None,
            wind_factor=wind_factor,
            name=comb.name,
            limit_state=comb.limit_state)
        out.append(result)
    return out


def run_serviceability(project: loads.Project, sections) -> list[Result]:
    """Те же сочетания, но на НОРМАТИВНЫХ нагрузках (II группа).

    Нужны основаниям: п. 5.6.26 СП 22 требует определять давление под
    подошвой «при нагрузках, принимаемых для расчёта оснований по
    деформациям», то есть без коэффициентов надёжности по нагрузке.
    Подставить туда расчётные усилия — завысить фундамент примерно на
    треть. Множители сочетаний (psi) остаются, снимается только gamma_f.
    """
    out: list[Result] = []
    for comb in loads.combinations():
        if comb.limit_state == 2:
            continue          # РСН-6 уже нормативное, его считает run_all
        forced = dataclasses.replace(comb, limit_state=2)
        out.extend(_run_one(project, sections, forced))
    return out


def _run_one(project: loads.Project, sections, comb) -> list[Result]:
    """Один прогон сочетания — общий код для обеих групп."""
    snow_cases = {c.name: c for c in loads.snow_cases(project)}
    wind = loads.wind_load(project)
    dead_factor = wind_factor = snow_factor = 0.0
    snow = None
    for name, factor in comb.terms:
        if name == "G":
            dead_factor = factor
        elif name == "W":
            wind_factor = factor
        elif name in snow_cases:
            snow, snow_factor = snow_cases[name], factor
        else:
            raise ValueError(f"{comb.name}: загружение «{name}» не собрано")
    return [run_case(project, sections,
                     dead=dead_factor != 0.0, dead_factor=dead_factor,
                     snow=snow if snow_factor else None,
                     snow_factor=snow_factor,
                     wind=wind if wind_factor else None,
                     wind_factor=wind_factor,
                     name=comb.name + " (норм.)",
                     limit_state=comb.limit_state)]
