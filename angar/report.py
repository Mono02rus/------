"""Расчётная записка из шаблона: `templates/report.md.j2`.

Что делает модуль и чего НЕ делает.

**Автоматически** собираются разделы, которые целиком посчитал движок:
2 (нагрузки), 3 (усилия), 4 (сечения и материал), 8 (масса). Каждое
число приходит вместе со ссылкой на пункт — источник не дописывается
руками в шаблоне, он едет вместе со значением из `angar.norms`.

**Руками** пишутся разделы 1 (схема и решения), 5 (узлы), 6 (тент),
7 (технологичность), 9 (чертежи), 10 (сводка до РД). Они лежат
файлами в `objects/<объект>/manual/` и подставляются как есть.
Инженерное суждение не автоматизируется, и притворяться иначе вредно:
незаполненный раздел печатается заглушкой с именем файла, а не
выпадает молча из записки.

**Метки `[Не проверено]`, `[Вывод]` и открытые вопросы** собираются
движком, а не набираются в шаблоне: их нельзя забыть поставить или
снять по невнимательности. Источники берутся оттуда же, откуда числа.

Шаблон получает СТРУКТУРУ, а не готовый текст. Готовый текст лежит
рядом — это `out/log.md`; если записку собирать из него, она станет
копией лога.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import frame as frame_mod
from . import loads, mass as mass_mod, norms, secondary as secondary_mod, sections

TEMPLATES = Path(__file__).parent / "templates"

# Разделы, которые пишет инженер: номер, заголовок, имя файла в manual/.
MANUAL_SECTIONS = (
    (1, "Исходные данные и конструктивная схема", "01-схема.md"),
    (5, "Узлы сопряжений", "05-узлы.md"),
    (6, "Тентовое покрытие", "06-тент.md"),
    (7, "Технологичность и унификация", "07-технологичность.md"),
    (9, "Чертежи и модель", "09-чертежи.md"),
    (10, "Сводка: что требуется до перехода к РД", "10-до-РД.md"),
)


@dataclass(frozen=True)
class Row:
    """Строка таблицы записки: величина, значение, источник."""

    name: str
    value: str
    source: str


def _q(value: float, unit: str, digits: int = 3) -> str:
    return f"{norms.ru(value, digits)} {unit}".rstrip()


def dead_rows(p: loads.Project, d: loads.DeadLoad) -> list[Row]:
    """Состав покрытия: нагрузка на 1 м2 поверхности и gamma_f по табл. 7.1."""
    rows = [Row(f"{it.name}{' (оценка)' if it.estimate else ''}",
                f"{norms.ru(it.q, 3)} кПа × γf = {norms.ru(g.value, 2)}", g.source)
            for it, g in d.items]
    rows.append(Row("Итого на поверхность",
                    f"{norms.ru(d.q_norm_surface, 3)} / {norms.ru(d.q_design_surface, 3)} кПа",
                    "сумма позиций, нормативная / расчётная"))
    rows.append(Row("То же на горизонтальную проекцию",
                    f"{norms.ru(d.q_norm_proj, 3)} / {norms.ru(d.q_design_proj, 3)} кПа",
                    f"переход S/l = {norms.ru(p.arc_factor, 3)}; п. 10.1 нормирует "
                    f"снег на проекцию, состав покрытия собран на поверхность"))
    rows.append(Row("Погонная на раму",
                    f"{norms.ru(d.line_norm, 2)} / {norms.ru(d.line_design, 2)} кН/м",
                    f"шаг рам {p.bay:g} м"))
    return rows


def snow_rows(p: loads.Project, cases: list[loads.SnowCase]) -> list[Row]:
    """Снеговая нагрузка: Sg, ce, ct и оба загружения рисунка Б.2."""
    c1 = cases[0]
    rows = [
        Row("Sg — вес снегового покрова", _q(c1.sg.value, "кПа", 2),
            c1.sg.source),
        Row("ce — снос ветром", _q(c1.ce.value, "", 2), c1.ce.source),
        Row("ct — термический", _q(c1.ct.value, "", 2), c1.ct.source),
        Row("γf — по нагрузке", _q(c1.gamma_f.value, "", 1),
            c1.gamma_f.source),
        Row("S0 в коньке (μ = 1)",
            _q(norms.snow_s0(c1.sg.value, 1.0, c1.ce.value,
                             c1.ct.value).value, "кПа", 2),
            norms.SNOW_S0_SOURCE + " — множителя 0,7 в действующей "
            "редакции нет (Изм. № 2 от 29.07.2019)"),
    ]
    for c in cases:
        rows.append(Row(f"Загружение {c.name}",
                        f"равнодействующая {norms.ru(c.resultant_norm, 1)} кН на раму "
                        f"(нормативная)", c.description))
    return rows


def wind_rows(p: loads.Project, w: loads.WindLoad) -> list[Row]:
    """Ветровая нагрузка: профиль, пульсации и коэффициенты по зонам."""
    rows = [
        Row("w0 — нормативное давление", _q(w.w0.value, "кПа", 2),
            w.w0.source),
        Row("h = h1 + 0,7f — эквивалентная высота",
            _q(p.wind_reference_height, "м", 2),
            "СП 20, прил. В, п. В.1.3"),
        Row("ze — эквивалентная высота", _q(w.ze, "м", 2),
            "СП 20, п. 11.1.5"),
        Row("k(ze) — профиль по высоте", _q(w.k.value, "", 3), w.k.source),
        Row("ζ(ze) — пульсации", _q(w.zeta.value, "", 3), w.zeta.source),
        Row("ν — коэффициент корреляции", _q(w.nu.value, "", 3), w.nu.source),
    ]
    for z in w.zones:
        rows.append(Row(z.name,
                        f"ce = {norms.ru(z.ce.value, 2, plus=True)}; "
                        f"w = {norms.ru(z.w_norm, 3, plus=True)} кПа "
                        f"(расч. {norms.ru(z.w_design, 3, plus=True)})", z.ce.source))
    return rows


def combination_rows(combos: list[loads.Combination]) -> list[Row]:
    return [Row(c.name,
                " + ".join(f"{k}×{norms.ru(v, 2)}" for k, v in c.terms)
                + (" (II группа)" if c.limit_state == 2 else ""),
                f"{c.purpose}. {c.source}")
            for c in combos]


def force_rows(results: list[frame_mod.Result]) -> list[dict]:
    """Усилия по РСН — таблица результатов FE-прогона."""
    return [{"name": r.name,
             "v": norms.ru(r.reaction_v, 1),
             "thrust": norms.ru(r.thrust, 1),
             "n": norms.ru(r.arch_n_min, 1),
             "m": norms.ru(r.arch_m_max, 1),
             "q": norms.ru(r.arch_q_max, 1),
             "m_col": norms.ru(r.column_m_base, 2),
             "tie": norms.ru(r.tie_force, 1),
             "note": ("затяжка провисла" if r.tie_slack else
                      "II группа" if r.limit_state == 2 else "")}
            for r in results]


def section_blocks(p: loads.Project, s: frame_mod.Sections,
                   picked: sections.PickedSections) -> list[dict]:
    """По элементу: профиль, расчётные длины, все выполненные проверки."""
    lefs = sections.design_lengths(p, s)
    out = []
    for element, chk in picked.checks.items():
        li, lo = lefs[element]
        steel = norms.steel_resistance(p.steel_grade, chk.profile.t)
        out.append({
            "element": element,
            "profile": chk.profile.name,
            "mass": norms.ru(chk.profile.mass, 1),
            "area": norms.ru(chk.profile.A, 2),
            "lef": f"{norms.ru(li, 2)} / {norms.ru(lo, 2)}",
            "ry": norms.ru(steel.Ry, 0),
            "ry_source": steel.source,
            "governing": chk.governing.name,
            "ratio": norms.ru(chk.governing.ratio, 3),
            "checks": [Row(c.name, f"{norms.ru(c.value, 1)} / {norms.ru(c.limit, 1)} "
                                   f"[{norms.ru(c.ratio, 2)}]", c.source)
                       for c in chk.used_checks],
        })
    return out


def mass_rows(mr: mass_mod.MassReport) -> list[Row]:
    fm = mr.frame_mass
    return [
        Row("Пояса арки (два, по дуге)", f"{norms.ru(fm.chords, 0)} кг/раму",
            "погонная масса сортамента ГОСТ 30245-2012"),
        Row("Решётка (зигзаг узел-в-узел)", f"{norms.ru(fm.lattice, 0)} кг/раму",
            "то же"),
        Row("Стойки", f"{norms.ru(fm.columns, 0)} кг/раму", "то же"),
        Row("Затяжка", f"{norms.ru(fm.tie, 0)} кг/раму",
            "круглый пруток, ρ = 7850 кг/м³"),
        Row("Рама целиком", f"{norms.ru(fm.total, 0)} кг", "сумма"),
        Row(f"Рам всего, {mr.frames} шт", f"{norms.ru(fm.total * mr.frames, 0)} кг",
            "поперечные рамы по длине здания"),
        Row("Прогоны покрытия", f"{norms.ru(mr.purlins_kg, 0)} кг",
            "подобранная прогон-ферма по всем рядам"
            if mr.purlins_kg else "не посчитаны"),
        Row("Связевые блоки", f"{norms.ru(mr.braces_kg, 0)} кг",
            "круглые тяжи под ветер с торца; стабилизирующие связи "
            "и распорки движок не считает"
            if mr.braces_kg else "не посчитаны"),
        Row("Стеновой фахверк", f"{norms.ru(mr.rails_kg, 0)} кг",
            "по периметру стен; в постоянную нагрузку ПОКРЫТИЯ не входит"
            if mr.rails_kg else "не посчитан"),
        Row("Каркас всего", f"{norms.ru(mr.total_kg, 0)} кг",
            "БЕЗ стабилизирующих связей, фасонок, фланцев и метизов"),
        Row("Надбавка на узлы и огрунтовку", f"×{norms.ru(mr.allowance, 2)}",
            "решение инженера, нормы величины не дают"),
    ]


def open_issues(p: loads.Project, picked: sections.PickedSections,
                mr: mass_mod.MassReport,
                results: list[frame_mod.Result],
                bracing=None, joint=None, footing=None,
                seismic=None) -> list[str]:
    """Оговорки записки: собираются движком, а не набираются руками.

    Сюда попадает всё, что расчёт знает про свою неполноту: позиции без
    подтверждённого веса, принятые прочтения норм, сработавшие
    нелинейности и решения инженера, вынесенные во входные данные.
    """
    issues: list[str] = []

    note = mass_mod.unverified_note(mr)
    if note:
        issues.append(note)
    iter_msg = mass_mod.check_self_weight_iteration(mr)
    if iter_msg:
        issues.append(iter_msg)

    slack = [r.name for r in results if r.tie_slack]
    if slack:
        issues.append(
            f"[Вывод] Затяжка провисает в {', '.join(slack)}: при ветровом "
            f"отсосе линейная модель даёт в ней сжатие, которого круглый "
            f"пруток не воспринимает. Схема пересобрана без затяжки, распор "
            f"идёт на стойки.")

    issues.append(
        f"[Вывод] Высота помещения для примечания 3 к табл. Д.1 СП 20 "
        f"принята {norms.ru(p.room_height, 1)} м"
        + (" (задана во входных данных)." if p.room_height_override is not None
           else " — по коньку свода; норма «высоту помещения» для сводчатого "
                "покрытия не определяет."))

    if p.tie_steel_grade:
        issues.append(
            f"Марка стали затяжки {p.tie_grade} назначена инженером отдельно "
            f"от марки каркаса {p.steel_grade}: табл. В.3 СП 16 нормирует "
            f"С245 только до 20 мм, а пруток "
            f"Ø{norms.ru(p.tie_diameter * 1e3, 0)} мм.")

    if p.column_group is not None:
        issues.append(
            f"Группа конструкций колонны принята {p.column_group} решением "
            f"инженера: примечание 2 к прил. В при стенке до 6 мм "
            f"автоматически даёт группу 4 («вспомогательные конструкции»), "
            f"под которую основная колонна постоянного здания по смыслу "
            f"не подходит.")

    if bracing is not None:
        need = [b for b in (bracing.roof_brace, bracing.column_brace)
                if b.needs_pretension]
        if need:
            worst = max(need, key=lambda b: b.slenderness)
            issues.append(
                f"Связи из круглой стали Ø{norms.ru(worst.diameter * 1e3, 0)} мм имеют "
                f"гибкость до {norms.ru(worst.slenderness, 0)} при пределе "
                f"{norms.ru(worst.slenderness_limit, 0)} по табл. 33 СП 16. Прочность "
                f"обеспечена с запасом, но без предварительного напряжения "
                f"(примечание 3 к табл. 33 — «тяжи с талрепами») ограничение "
                f"гибкости не снимается. Талрепы назначает инженер.")
        issues.append(
            f"[Вывод] Продольная схема посчитана замкнутыми формулами, а не "
            f"пространственной моделью: путь силы «торец → связевая ферма "
            f"покрытия → {bracing.blocks} вертикальных блока → фундамент» "
            f"статически определим по построению. Пространственная работа "
            f"каркаса (совместность рам, кручение здания) не проверялась.")
        issues.append(
            "[Не проверено] Движок считает только связевые блоки, "
            "воспринимающие ветер с торца. Стабилизирующие связи — "
            "распорки и раскрепление сжатых поясов ферм и колонн из "
            "плоскости, на которое опираются расчётные длины, — он не "
            "подбирает; их состав и вес остаются за инженером.")

    issues.append(
        "[Вывод] Ферма арки моделируется приведённым стержнем с жёсткостями "
        "из площадей поясов; податливость решётки не учтена. Явная "
        "стержневая ферма даст вторую опору: распор и глобальный момент "
        "двух моделей обязаны сойтись.")
    issues.append(
        "[Вывод] Границы ветровых зон свода и интерполяция ce1 по высоте "
        "стены сняты с рисунка В.5 — текстом нормы они не заданы.")
    if joint is not None:
        issues.append(
            f"[Не проверено] Узел фермы посчитан по формуле {joint.formula} "
            f"прил. Л СП 16.13330.2011 (использование "
            f"{norms.ru(joint.ratio, 2)}), но "
            f"ВТОРОЙ ОПОРЫ у этой проверки нет: формулы сняты с рендера "
            f"страниц, решённого числового примера в источниках нет, сверка "
            f"с EN 1993-1-8 (табл. 7.10-7.13) не сделана. Метка снимается "
            f"только после неё.")
    else:
        issues.append(
            "[Не проверено] Узлы ферм из ГСП на продавливание стенки пояса "
            "(прил. Л СП 16.2011).")
    if footing is not None:
        issues.append(
            f"[Не проверено] Фундамент {norms.ru(footing.width, 1)}×"
            f"{norms.ru(footing.length, 1)} м "
            f"подобран по УСЛОВНОМУ R0 = {norms.ru(p.soil_r0, 0)} кПа для грунта "
            f"«{p.soil_kind}». Инженерно-геологических изысканий нет, а "
            f"п. Б.1 СП 22 разрешает значения прил. Б только для "
            f"предварительного определения размеров. Это прикидка объёмов, "
            f"а не проект фундамента.")
    if seismic is not None and seismic.required:
        issues.append(seismic.message)
        for note in seismic.notes:
            issues.append(note)
    issues.append(
        "[Не проверено] Несущая способность тентового полотна под снеговую "
        "нагрузку: нужны паспортные данные изготовителя.")
    return issues


def manual_sections(object_dir: Path) -> list[dict]:
    """Разделы, которые пишет инженер. Пустой — заглушка, а не пропуск."""
    out = []
    for number, title, filename in MANUAL_SECTIONS:
        path = object_dir / "manual" / filename
        text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        out.append({"number": number, "title": title,
                    "path": f"manual/{filename}", "text": text})
    return out


def build(object_dir: Path, p: loads.Project, s: frame_mod.Sections,
          results: list[frame_mod.Result], picked: sections.PickedSections,
          mr: mass_mod.MassReport, secondary=None,
          bracing=None, joint=None, footing=None,
          seismic=None) -> str:
    """Собрать записку. Возвращает готовый markdown."""
    dead = loads.dead_load(p)
    snow = loads.snow_cases(p)
    wind = loads.wind_load(p)
    r6 = next((r for r in results if r.limit_state == 2), None)
    defl = norms.deflection_limit(p.span, room_height_m=p.room_height)
    temp = norms.design_temperature(p.station)

    env = Environment(loader=FileSystemLoader(TEMPLATES),
                      undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    # Записка — русский документ: десятичный разделитель запятая.
    # Фильтр один на весь шаблон, чтобы «4.5 мм» не проскочило нигде.
    env.filters["ru"] = norms.ru
    return env.get_template("report.md.j2").render(
        p=p,
        station_note=p.station_note,
        temperature=temp,
        dead=dead_rows(p, dead),
        snow=snow_rows(p, snow),
        wind=wind_rows(p, wind),
        combos=combination_rows(loads.combinations()),
        forces=force_rows(results),
        elements=section_blocks(p, s, picked),
        tie=picked.tie,
        mass=mass_rows(mr),
        deflection={"value": norms.ru(r6.deflection * 1000, 1) if r6 else "—",
                    "limit": norms.ru(p.span / defl.value * 1000, 1),
                    "ratio": f"1/{norms.ru(defl.value, 0)}",
                    "source": defl.source},
        secondary=secondary,
        bracing=bracing,
        joint=joint,
        footing=footing,
        seismic=seismic,
        joint_source=secondary_mod.JOINT_BETA_SOURCE,
        issues=open_issues(p, picked, mr, results, bracing, joint, footing,
                           seismic),
        manual=manual_sections(object_dir),
    )
