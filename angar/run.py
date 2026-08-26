"""Точка входа по объекту: python -m angar.run objects/<объект>.

Читает `входные.yaml`, гоняет все РСН, подбирает сечения перебором
сортамента, проверяет затяжку, считает массу и прогиб. Результат — в
`objects/<объект>/out/result.yaml` вместе с `log.md`, где у каждого
числа виден источник.

Сечения во входных данных не задаются — движок подбирает их сам, а
`схема:` описывает только решения, которые подбором не берутся: высоту
фермы, разбивку решётки, затяжку. Отсюда замкнутый круг: жёсткости
зависят от сечений, усилия — от жёсткостей, сечения — от усилий.
Разрывается он итерацией `iterate`: стартовая рама собирается на
произвольных профилях и пересобирается, пока подбор не перестанет
менять сечения.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import yaml

from . import (bracing as bracing_mod, foundation as foundation_mod,
               joints as joints_mod, loads, seismic as seismic_mod,
               mass as mass_mod, norms, pipeline, report, secondary,
               sections)
from .frame import Sections


def _initial_sections(p: loads.Project) -> Sections:
    """Стартовые сечения для первой сборки рамы.

    Это НЕ результат подбора, а стартовая точка итерации: рама
    статически НЕопределима (двухшарнирная арка на защемлённых стойках,
    распор делится между затяжкой и стойками по их жёсткостям), поэтому
    усилия от сечений зависят, и заметно: на объекте Челнов первая же
    пересборка меняет пояс с □60x60x3 на □50x50x3.5. Стартовые профили
    произвольны, сходимость обеспечивает `iterate`, а не удачный старт.
    """
    return Sections(chord=norms.find_profile(80, 80, 4),
                    lattice=norms.find_profile(50, 50, 3),
                    column=norms.find_profile(140, 140, 5),
                    truss_h=p.truss_h, n_panel=p.n_panel,
                    tie_diameter=p.tie_diameter)


def iterate(p: loads.Project, log: list[str] | None = None):
    """Итерация «прогон -> подбор» до стабилизации сечений.

    Жёсткости меняются от сечений, усилия — от жёсткостей (упругая
    затяжка делит распор со стойками нелинейно по жёсткостям), поэтому
    подбор повторяется до неизменности сечений. Используется и точкой
    входа, и регресс-тестом объекта: эталон обязан сниматься тем же
    путём, что и рабочий прогон.
    """
    s = _initial_sections(p)
    prev = {}
    picked = None
    results = None
    for _it in range(1, 7):
        results = pipeline.run_all(p, s)
        picked = sections.pick_all(p, s, results)
        missing = [el for el, c in picked.checks.items() if c is None]
        if missing:
            raise norms.OutOfScope(
                f"сортамент исчерпан для: {', '.join(missing)} — менять "
                f"схему или сталь, занижать проверки нельзя")
        cur = {el: c.profile.name for el, c in picked.checks.items()}
        if log is not None:
            log.append(f"- итерация {_it}: {cur}")
        if cur == prev:
            return s, results, picked
        prev = cur
        s = picked.frame_sections()
    if log is not None:
        log.append("ВНИМАНИЕ: подбор не стабилизировался за 6 итераций")
    return s, results, picked


def run(object_dir: str | Path) -> Path:
    """Полный прогон объекта; вернуть каталог с результатом."""
    object_dir = Path(object_dir)
    p = loads.read_input(object_dir / "входные.yaml")
    lines: list[str] = [f"# Прогон объекта {p.code}", ""]

    # Итерация подбора описана в `iterate`.
    s1, results2, picked2 = iterate(p, log=lines)

    dead = loads.dead_load(p)
    # Вторичные элементы: прогоны и фахверк. Считаются после подбора рамы —
    # снеговое загружение и ветер у них те же, а на усилия в раме их
    # собственный вес входит через состав покрытия во `входные.yaml`.
    snow_c1 = {c.name: c for c in loads.snow_cases(p)}["С1"]
    sec = secondary.pick_secondary(p, snow_c1, loads.wind_load(p), dead,
                                   gamma_n_val=norms.gamma_n(p.kc_class).value)
    br = bracing_mod.check_bracing(
        p, diameter=p.brace_diameter, blocks=p.bracing_blocks,
        gamma_n_val=norms.gamma_n(p.kc_class).value, grade=p.steel_grade)
    d_panel = p.arc_length / s1.n_panel
    alpha_lat = math.degrees(math.atan(s1.truss_h / d_panel))
    joint = joints_mod.punching(
        s1.chord, s1.lattice,
        # усилие СО ЗНАКОМ: в решётке арки сжатие, отсюда минус
        n_brace=-picked2.forces["решётка"].n_compression_max,
        alpha_deg=alpha_lat, gap=p.joint_gap * 1e3,
        chord_force=-picked2.forces["пояс"].n_compression_max,
        ry_chord=norms.steel_resistance(p.steel_grade, s1.chord.t).Ry,
        ry_lattice=norms.steel_resistance(p.steel_grade, s1.lattice.t).Ry)
    serv = pipeline.run_serviceability(p, s1)
    footing, footings = foundation_mod.pick_footing(
        p, serv, r0=p.soil_r0, soil=p.soil_kind, depth=p.foundation_depth,
        gamma_soil=p.soil_gamma)
    mr = mass_mod.report(p, dead, s1, secondary=sec, bracing=br)
    iter_msg = mass_mod.check_self_weight_iteration(mr)
    r6 = next(r for r in results2 if r.name == "РСН-6")
    defl_limit = norms.deflection_limit(p.span, room_height_m=p.room_height)

    # --- журнал с источниками -------------------------------------------
    for el, chk in picked2.checks.items():
        li, lo = sections.design_lengths(p, s1)[el]
        lines.append(f"\n## {el}: {chk.profile.name}, {chk.profile.mass:.1f} кг/м")
        lines.append(f"- расчётные длины: lef_in={li:.2f} м, lef_out={lo:.2f} м "
                     f"(СП 16, табл. 24 / прил. И)")
        for c in chk.used_checks:
            lines.append(f"- {c.name}: {c.value:.1f} / {c.limit:.1f} "
                         f"[{c.ratio:.2f}] — {c.source}")
    tie = picked2.tie
    lines.append(f"\n## затяжка Ø{p.tie_diameter * 1e3:.0f} мм, марка {p.tie_grade}")
    if tie.used:
        lines.append(f"- {tie.name}: {tie.value:.1f} / {tie.limit:.1f} "
                     f"[{tie.ratio:.2f}] — {tie.source}")
    else:
        lines.append("- растяжения нет ни в одном РСН — проверка выключена")
    lines.append(f"\n## масса каркаса")
    fm = mr.frame_mass
    lines.append(f"- рама: пояс {fm.chords:.0f} + решётка {fm.lattice:.0f} + "
                 f"стойки {fm.columns:.0f} + затяжка {fm.tie:.0f} кг")
    lines.append(f"- всего {mr.total_kg:.0f} кг на {mr.frames} рам "
                 f"(прогоны и связи — вне движка, этап 4)")
    if iter_msg:
        lines.append(f"- **{iter_msg}**")
    else:
        lines.append(f"- итерация собственного веса по ферме сошлась: "
                     f"расхождение {mr.deviation * 100:+.1f} % в пределах 10 %")
    unverified = mass_mod.unverified_note(mr)
    if unverified:
        lines.append(f"- {unverified}")
    pu, ra = sec.purlin, sec.rail
    lines.append(f"\n## прогон-ферма h={p.purlin_h * 1000:.0f} мм, "
                 f"{p.n_purlin} рядов")
    lines.append(f"- пояс {pu.chord.name}, решётка {pu.lattice.name}, "
                 f"{pu.mass_per_m:.1f} кг/м; d/D = "
                 f"{pu.lattice.h / pu.chord.h:.2f} ({secondary.JOINT_BETA_SOURCE})")
    lines.append(f"- определяющий ряд у x={pu.row.x:.2f} м, наклон "
                 f"{pu.row.alpha_deg:.1f}°, q={pu.forces.q:.2f} кН/м, "
                 f"M={pu.forces.moment:.2f} кН*м")
    for c in pu.chord_check.used_checks:
        lines.append(f"- пояс, {c.name}: {c.value:.1f} / {c.limit:.1f} "
                     f"[{c.ratio:.2f}] — {c.source}")
    lines.append(f"- прогиб {pu.deflection * 1000:.1f} мм против "
                 f"{pu.deflection_limit * 1000:.1f} мм")
    lines.append(f"\n## стеновой фахверк, {p.n_wall_rail} ряда")
    lines.append(f"- {ra.profile.name}, шаг {ra.step:.2f} м, "
                 f"M_ветра={ra.m_wind:.2f} + M_веса={ra.m_dead:.3f} кН*м")
    lines.append(f"- прочность (43): {ra.sigma:.1f} / {ra.limit:.1f} "
                 f"[{ra.ratio:.2f}] — СП 16, п. 8.2.1, формула (43)")
    lines.append(f"- прогиб {ra.deflection * 1000:.1f} мм против "
                 f"{ra.deflection_limit * 1000:.1f} мм")

    seis = seismic_mod.verdict(p.seismic_intensity)
    lines.append(f"\n## сейсмика")
    lines.append(f"- {seis.message}")
    for note in seis.notes:
        lines.append(f"- {note}")

    lines.append(f"\n## фундамент под стойку")
    lines.append(f"- подошва {footing.width:.1f} x {footing.length:.1f} м на "
                 f"отметке -{p.foundation_depth:.3f}, грунт {p.soil_kind}, "
                 f"R0 = {p.soil_r0:g} кПа (условно, изысканий нет)")
    lines.append(f"- определяет {footing.combination}: N={footing.n:.1f} кН, "
                 f"M={footing.m:.2f} кН*м, e={footing.eccentricity:.3f} м "
                 f"при b/6 = {footing.width / 6:.3f} м")
    lines.append(f"- давление {footing.p_mean:.0f} среднее / {footing.p_max:.0f} "
                 f"краевое при R = {footing.r:.0f} кПа "
                 f"({foundation_mod.SOURCE_EDGE})")
    lines.append(f"- {foundation_mod.SOURCE_R}")

    lines.append(f"\n## узел фермы: продавливание стенки пояса")
    lines.append(f"- формула {joint.formula}, использование {joint.ratio:.3f}; "
                 f"раскос вблизи примыкания (Л.4) {joint.lattice_ratio:.3f}")
    lines.append(f"- d/D = {joint.beta:.2f}, g/b = {joint.gap_ratio:.3f} при "
                 f"зазоре {p.joint_gap * 1e3:.0f} мм, γd = {joint.gamma_d:.1f}, "
                 f"γD = {joint.gamma_D:.2f}")
    lines.append(f"- {joint.source}")

    lines.append(f"\n## связи и ветер на торец")
    lines.append(f"- торец {br.wind.area:.1f} м², ce = {br.wind.ce_sum:.1f} "
                 f"(табл. В.2: наветренная + подветренная), "
                 f"w = {br.wind.w_design:.3f} кПа")
    lines.append(f"- сила на торец {br.wind.force_total:.1f} кН, на уровень "
                 f"покрытия {br.wind.force_roof:.1f} кН, блоков {br.blocks}")
    for b in (br.roof_brace, br.column_brace):
        lines.append(f"- {b.name}: Ø{b.diameter * 1e3:.0f} мм, l={b.length:.2f} м, "
                     f"N={b.force:.1f} кН, σ={b.sigma:.1f}/{b.limit:.1f} "
                     f"[{b.ratio:.2f}] — {b.source}")
        if b.needs_pretension:
            lines.append(f"  **гибкость {b.slenderness:.0f} против предела "
                         f"{b.slenderness_limit:.0f} — без предварительного "
                         f"напряжения (талрепов) табл. 33 не проходит**")

    lines.append(f"\n## прогиб РСН-6")
    lines.append(f"- {r6.deflection * 1000:.1f} мм против предела "
                 f"{p.span / defl_limit.value * 1000:.1f} мм ({defl_limit.source})")
    slack = [r.name for r in results2 if r.tie_slack]
    if slack:
        lines.append(f"\nВНИМАНИЕ: затяжка провисла в {', '.join(slack)} — "
                     f"распор идёт на стойки.")

    out = object_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "отчёт.md").write_text(
        report.build(object_dir, p, s1, results2, picked2, mr, sec, br,
                     joint, footing, seis),
        encoding="utf-8")

    def _f(x: float) -> float:
        return float(x)   # anastruct отдаёт np.float64, yaml его не берёт

    result = {
        "шифр": p.code,
        "сечения": {el: {"профиль": chk.profile.name,
                         "масса_кг_м": round(chk.profile.mass, 1),
                         "использование": round(_f(chk.governing.ratio), 3),
                         "определяющая": chk.governing.name}
                    for el, chk in picked2.checks.items()},
        "затяжка": {"диаметр_мм": p.tie_diameter * 1e3,
                    "марка": p.tie_grade,
                    "использование": round(_f(tie.ratio), 3)},
        "прогон": {"пояс": pu.chord.name, "решётка": pu.lattice.name,
                   "кг_м": round(pu.mass_per_m, 1),
                   "использование": round(_f(pu.chord_check.governing.ratio), 3)},
        "фахверк": {"профиль": ra.profile.name,
                    "использование": round(_f(ra.ratio), 3)},
        "масса_кг": round(mr.total_kg),
        "итерация_веса": iter_msg or "в пределах 10 %",
        "усилия": {r.name: {"V_кН": round(_f(r.reaction_v), 1),
                            "M_арки_кНм": round(_f(r.arch_m_max), 1),
                            "Q_арки_кН": round(_f(r.arch_q_max), 1),
                            "M_базы_кНм": round(_f(r.column_m_base), 1)}
                   for r in results2},
        "источники": "\n".join(lines),
    }
    (out / "result.yaml").write_text(
        yaml.safe_dump(result, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    print("\n".join(lines))
    print(f"\nРезультат: {out/'result.yaml'}\nЖурнал:   {out/'log.md'}\nЗаписка:  {out/'отчёт.md'}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("использование: python -m angar.run objects/<объект>")
    run(sys.argv[1])
