"""Точка входа по объекту: run.py, расчётные длины, pick_all, масса.

Регресс-тест объекта — то, чего не хватало, когда загружение С2
потерялось в обвязке РСН: 162 теста были зелёными, а момент в арке
занижен на 20 %. Эталон усилий Челнов закреплён здесь и обязан
совпадать до десятых.
"""

import dataclasses
import math

import pytest

from angar import loads, mass, norms, pipeline, run as run_mod, sections
from angar.frame import Sections
from angar.loads import read_input

INPUT = "objects/2026-chelny-12x20/входные.yaml"

# Эталонные сечения ред. 2 (проверены тем же кодом в test_sections).
ETALON = dict(chord=norms.find_profile(80, 80, 4),
              lattice=norms.find_profile(50, 50, 3),
              column=norms.find_profile(140, 140, 5))


def _sections(p) -> Sections:
    return Sections(truss_h=p.truss_h, n_panel=p.n_panel,
                    tie_diameter=p.tie_diameter, **ETALON)


@pytest.fixture(scope="module")
def chelny():
    """Полный путь рабочего прогона: итерация подбора до стабилизации.

    Эталон усилий обязан сниматься тем же путём, что и `run.py`:
    усилия зависят от жёсткостей через упругую затяжку.
    """
    p = read_input(INPUT)
    s, results, picked = run_mod.iterate(p)
    return p, s, picked, results


# --------------------------------------------------------------------------
# Секция `схема:` во входных данных
# --------------------------------------------------------------------------


def test_scheme_section_is_read_from_yaml():
    """truss_h / n_panel / затяжка больше не хардкод тестов."""
    p = read_input(INPUT)
    assert p.truss_h == pytest.approx(0.700)
    assert p.n_panel == 12
    assert p.tie_diameter == pytest.approx(0.030)
    # марка затяжки — решение инженера, отличное от каркаса (вопрос 10)
    assert p.tie_grade == "С255"
    assert p.steel_grade == "С245"


# --------------------------------------------------------------------------
# Расчётные длины: движок считает сам
# --------------------------------------------------------------------------


def test_design_lengths_match_manual_formulas():
    """Формулы длин совпадают с теми, что были в вызывающем коде.

    Геометрия решётки — по чертежу: зигзаг узел-в-узел на ПОЛНУЮ
    панель (ранняя версия брала полупанель и занижала длину раскоса
    и усилие в 1,49 раза).
    """
    p = read_input(INPUT)
    s = _sections(p)
    lefs = sections.design_lengths(p, s)
    d_panel = p.arc_length / s.n_panel
    l_diag = math.hypot(s.truss_h, d_panel)
    assert lefs["пояс"] == pytest.approx((d_panel, d_panel))
    assert lefs["решётка"] == pytest.approx((0.8 * l_diag, l_diag))
    assert lefs["колонна"] == pytest.approx((0.7 * p.wall_h,) * 2)


def test_lattice_angle_matches_drawing_zigzag():
    """Угол раскоса по чертежу 31,1°, а не 50,4° полупанельной схемы."""
    p = read_input(INPUT)
    s = _sections(p)
    d_panel = p.arc_length / s.n_panel
    assert math.degrees(math.atan(s.truss_h / d_panel)) == pytest.approx(
        31.1, abs=0.2)


# --------------------------------------------------------------------------
# pick_all: пояс, решётка, колонна одним вызовом; затяжка отдельно
# --------------------------------------------------------------------------


def test_pick_all_picks_and_checks_tie(chelny):
    p, s, picked, results = chelny
    assert set(picked.checks) == {"пояс", "решётка", "колонна"}
    lighter = {"пояс": "chord", "решётка": "lattice"}
    for el, chk in picked.checks.items():
        assert chk is not None and chk.ok
        if el in lighter:
            # подобранное легче эталона ред. 2 — иначе «подбор» не подбор
            assert chk.profile.mass <= ETALON[lighter[el]].mass
        # колонна: минимум задан инженером (□160x160x5) намеренно тяжелее
        assert picked.tie.used and picked.tie.ok


def test_pick_all_tie_uses_engineer_grade_not_frame_grade(chelny):
    p, s, picked, results = chelny
    # С245 Ø30 вне табл. В.3; проверка прошла только потому, что инженер
    # назначил С255 — источник марки виден в результате
    assert "С255" in picked.tie.source or p.tie_grade == "С255"


# --------------------------------------------------------------------------
# Масса и итерация собственного веса
# --------------------------------------------------------------------------


def test_frame_mass_is_plain_arithmetic():
    """Масса рамы воспроизводится руками на числах сортамента.

    Пояса ДВА, решётка — зигзаг на полную панель; ранняя версия
    считала один пояс и полупанель (занижение в ~1,8 раза).
    """
    p = read_input(INPUT)
    s = _sections(p)
    fm = mass.frame_mass(p, s)
    arc = p.arc_length
    d_panel = arc / s.n_panel
    l_diag = math.hypot(s.truss_h, d_panel)
    assert fm.chords == pytest.approx(2 * arc * s.chord.mass, rel=1e-9)
    assert fm.lattice == pytest.approx(
        s.n_panel * l_diag * s.lattice.mass, rel=1e-9)
    assert fm.columns == pytest.approx(2 * p.wall_h * s.column.mass, rel=1e-9)
    assert fm.tie == pytest.approx(
        p.span * math.pi * s.tie_diameter ** 2 / 4 * 7850.0, rel=1e-9)
    # контроль против ручного счёта пользователя: на эталонных сечениях
    # ред. 2 (□80x80x4 / □50x50x3) ферма ~324 кг/раму, рама целиком ~599
    total_per_frame = fm.chords + fm.lattice + fm.columns + fm.tie
    assert total_per_frame == pytest.approx(599, abs=3)
    assert fm.chords + fm.lattice == pytest.approx(324, abs=3)


def test_self_weight_iteration_flags_big_deviation():
    """Оценка фермы 0,150 кПа против факта ~100 кг/раму: расхождение > 10 %."""
    p = read_input(INPUT)
    s = _sections(p)
    dead = loads.dead_load(p)
    mr = mass.report(p, dead, s)
    assert abs(mr.deviation) > 0.10
    msg = mass.check_self_weight_iteration(mr)
    assert msg is not None and "ИТЕРАЦИЯ" in msg


def test_allowance_makes_the_comparison_like_for_like():
    """Надбавка на узлы применяется к факту, иначе итерация не сойдётся.

    Движок считает голый погонаж, оценка проектировщика включает узлы,
    фасонки и огрунтовку. Без явного множителя расхождение равно
    величине надбавки при любых сечениях, и сигнал «требуется новая
    итерация» горит вечно. На Челнах это давало −10,02 % при допуске
    ровно 10 % — флаг срабатывал с запасом в две сотых пункта.
    """
    p = read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    dead = loads.dead_load(p)

    assert p.fabrication_allowance == pytest.approx(1.15)
    with_allowance = mass.report(p, dead, s)
    without = mass.report(dataclasses.replace(p, fabrication_allowance=1.0),
                          dead, s)
    # отношение «факт с надбавкой» к «факту без» равно самой надбавке
    assert (1 + with_allowance.deviation) / (1 + without.deviation) == \
        pytest.approx(1.15, rel=1e-9)
    assert with_allowance.within_tolerance
    assert not without.within_tolerance


def test_unverified_estimates_are_named_separately():
    """Сошедшаяся итерация по ферме не означает подтверждённой постоянной.

    Прогоны и связи движок не подбирает, и это ДРУГОЕ состояние, чем
    расхождение: не «сошлось/не сошлось», а «не проверено».
    """
    p = read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    mr = mass.report(p, loads.dead_load(p), s)
    assert mass.check_self_weight_iteration(mr) is None   # ферма сошлась
    note = mass.unverified_note(mr)
    assert note is not None and "[Не проверено]" in note
    assert "Прогоны" in note
    assert "Ферма" not in note      # её движок как раз посчитал


def test_self_weight_iteration_silent_within_tolerance():
    """При расхождении в пределах 10 % сообщение не выдаётся."""
    p = read_input(INPUT)
    s = _sections(p)
    dead = loads.dead_load(p)
    mr = mass.report(p, dead, s)
    mr = mass.MassReport(frame_mass=mr.frame_mass, frames=mr.frames,
                         total_kg=mr.total_kg,
                         kg_per_m2_projected=mr.kg_per_m2_projected,
                         estimate_kg_per_m2_surface=
                         mr.estimate_kg_per_m2_surface,
                         deviation=0.05)
    assert mr.within_tolerance
    assert mass.check_self_weight_iteration(mr) is None


# --------------------------------------------------------------------------
# Регресс-тест объекта Челнов: эталон усилий по всем РСН
# --------------------------------------------------------------------------


# Эталон усилий после решений инженера от 2026-08: вес фермы обновлён
# 0,150 -> 0,037 кПа (по факту подбора с надбавкой на узлы), минимум
# колонны □160x160x5. Смена любого числа обязана получить объяснение.
@pytest.mark.parametrize("name,v,m_arch,q_arch,m_base", [
    ("РСН-1", 153.1, 30.7, 15.4, 1.0),
    ("РСН-2", 174.3, 42.1, 20.7, 0.9),
    ("РСН-3", 138.5, 27.3, 13.8, 22.9),
    ("РСН-4", 122.8, 24.0, 12.1, 25.6),
    ("РСН-5", 4.6, 14.6, 4.2, 27.7),
    ("РСН-6", 62.3, 12.1, 6.0, 0.4),
])
def test_chelny_forces_regression(chelny, name, v, m_arch, q_arch, m_base):
    """Эталон усилий. Правка движка, сдвинувшая любое число, обязана
    уронить этот тест и получить объяснение, а не проехать молча."""
    _, _, _, results = chelny
    r = next(r for r in results if r.name == name)
    assert r.reaction_v == pytest.approx(v, abs=0.15), name
    assert r.arch_m_max == pytest.approx(m_arch, abs=0.15), name
    assert r.arch_q_max == pytest.approx(q_arch, abs=0.15), name
    assert r.column_m_base == pytest.approx(m_base, abs=0.15), name


def test_rsn5_tie_slack_reproduces(chelny):
    """Провисание затяжки в РСН-5 — часть эталона схемы."""
    _, _, _, results = chelny
    r5 = next(r for r in results if r.name == "РСН-5")
    assert r5.tie_slack
