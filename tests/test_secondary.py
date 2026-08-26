"""Прогоны покрытия: разрезная балка и её вторая опора.

Замкнутые формулы `M = qL²/8`, `Q = qL/2`, `f = 5qL⁴/(384EI)` известны из
сопромата, и проверять их «по памяти» незачем — рядом стоит FE-солвер
`anastruct`, уже сверенный на эталонах. Тест гоняет ту же балку через
него и требует совпадения. Так правильность не зависит ни от чьей
памяти, включая мою.
"""

import math

import pytest
from anastruct import SystemElements

from angar import loads, norms, secondary

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def chelny():
    p = loads.read_input(INPUT)
    dead = loads.dead_load(p)
    snow = {c.name: c for c in loads.snow_cases(p)}["С1"]
    wind = loads.wind_load(p)
    rows = secondary.purlin_line_loads(p, snow, wind, 11, dead)
    return p, rows


# --------------------------------------------------------------------------
# Вторая опора: замкнутое решение против FE
# --------------------------------------------------------------------------


def test_simple_beam_matches_the_fe_solver():
    """M, Q и прогиб разрезной балки совпадают с anastruct."""
    q, span, ei = 4.5, 5.0, 3.0e4
    beam = secondary.BeamForces(q=q, span=span)

    # Балка режется на элементы не ради точности усилий, а ради прогиба:
    # `get_node_displacements` отдаёт перемещения ТОЛЬКО в узлах, и у
    # цельного элемента узлы — это опоры, где прогиб нулевой по условию.
    n = 10
    ss = SystemElements(EA=1e9, EI=ei)
    for i in range(n):
        ss.add_element([[span * i / n, 0], [span * (i + 1) / n, 0]])
    ss.add_support_hinged(1)
    ss.add_support_roll(n + 1)
    for i in range(1, n + 1):
        ss.q_load(q=-q, element_id=i, direction="y")
    ss.solve()
    res = ss.get_element_results(element_id=n // 2)

    # знак момента у anastruct противоположен привычному: пролётный
    # момент приходит в Mmin, поэтому берётся модуль обоих экстремумов —
    # ровно как в `frame.solve`
    m_fe = max(abs(res["Mmax"]), abs(res["Mmin"]))
    assert beam.moment == pytest.approx(m_fe, rel=1e-3)
    # поперечная сила максимальна у опоры, а не в середине пролёта
    at_support = ss.get_element_results(element_id=1)
    q_fe = max(abs(at_support["Qmax"]), abs(at_support["Qmin"]))
    assert beam.shear == pytest.approx(q_fe, rel=1e-3)
    uy = max(abs(d["uy"]) for d in ss.get_node_displacements())
    assert beam.deflection(ei) == pytest.approx(uy, rel=1e-2)


def test_closed_form_is_plain_arithmetic():
    """qL²/8 и qL/2 — на числах, без солвера."""
    beam = secondary.BeamForces(q=4.642, span=5.0)
    assert beam.moment == pytest.approx(4.642 * 25 / 8)
    assert beam.shear == pytest.approx(4.642 * 2.5)


# --------------------------------------------------------------------------
# Грузовые ширины: три нагрузки — три разные ширины
# --------------------------------------------------------------------------


def test_snow_uses_projection_and_dead_uses_surface(chelny):
    """Постоянная — по дуге, снег — по проекции; на пяте разница максимальна.

    В коньке alpha = 0 и ширины совпадают; у пяты alpha = 53° и снеговая
    грузовая полоса вдвое уже. Если перепутать, снег у пяты вырастет в
    1/cos²(53°) = 2,8 раза.
    """
    p, rows = chelny
    ridge = min(rows, key=lambda r: r.alpha_deg)
    spring = max(rows, key=lambda r: r.alpha_deg)
    assert ridge.alpha_deg == pytest.approx(0.0, abs=0.1)
    assert spring.alpha_deg == pytest.approx(53.1, abs=0.3)

    step = p.arc_length / 10
    ca = math.cos(math.radians(spring.alpha_deg))
    dead = loads.dead_load(p)
    assert spring.dead_norm == pytest.approx(
        dead.q_norm_surface * step * ca, rel=1e-9)
    # у снега cos в квадрате: ширина по проекции плюс проекция на нормаль
    s0 = {c.name: c for c in loads.snow_cases(p)}["С1"].q_at(spring.x) / p.bay
    assert spring.snow_norm == pytest.approx(s0 * step * ca * ca, rel=1e-9)


def test_ridge_row_is_the_worst(chelny):
    """Определяет конёк: там mu = 1 и наклона нет."""
    _p, rows = chelny
    worst = max(rows, key=lambda r: r.q_down)
    assert worst.alpha_deg == pytest.approx(0.0, abs=0.1)
    assert worst.q_down == pytest.approx(4.64, abs=0.05)


def test_uplift_does_not_govern_but_is_computed(chelny):
    """Отсос покрытие поднимает, но снега не перебивает — и это посчитано."""
    _p, rows = chelny
    assert all(r.wind_design < 0 for r in rows), "на своде всюду отсос"
    assert all(r.q_up < r.q_down for r in rows)
    assert max(r.q_up for r in rows) > 0, "отрыв обязан быть ненулевым"


# --------------------------------------------------------------------------
# Проверка прогона-фермы
# --------------------------------------------------------------------------


def test_purlin_of_edition_2_passes_the_corrected_snow(chelny):
    """Прогон-ферма ред. 2 (h = 300, пояса □60x40x3) проходит и при Sg = 2,25.

    Момент вырос с 8,66 до 14,5 кН·м — ровно во столько, во сколько
    вырос снег, — но сечение принято конструктивно и запас остался.
    """
    p, rows = chelny
    worst = max(rows, key=lambda r: max(r.q_down, r.q_up))
    chk = secondary.check_purlin(
        p, worst, chord=norms.find_profile(60, 40, 3),
        lattice=norms.find_profile(40, 40, 3), height=0.300, lat_step=0.500,
        n_lat=11, gamma_n_val=norms.gamma_n(p.kc_class).value,
        grade=p.steel_grade)

    assert chk.forces.moment == pytest.approx(14.5, abs=0.2)
    assert chk.ok
    assert chk.deflection < chk.deflection_limit / 5


def test_lattice_of_edition_2_is_outside_gost_30245_but_not_illegal():
    """□25×25×2 нет в ГОСТ 30245 — но это не значит «применять нельзя».

    Минимальный квадратный профиль 30245 — 40×40, и движок позицию не
    выдумывает, а падает. Однако 25×25×2 есть в ГОСТ 32931-2015 «Трубы
    стальные профильные ДЛЯ МЕТАЛЛОКОНСТРУКЦИЙ» (табл. А.1), поэтому
    решётка прогона ред. 2 ошибкой не является — там просто другой
    стандарт. Сообщение об отказе обязано это говорить, иначе движок
    выдаёт границу своих данных за требование нормы.
    """
    with pytest.raises(norms.OutOfScope) as e:
        norms.find_profile(25, 25, 2)
    assert "32931" in str(e.value), "отказ обязан назвать альтернативу"
    assert "нельзя" in str(e.value)


def test_joint_ratio_stays_inside_annex_l(chelny):
    """Раскос не крупнее 0,9 пояса — область действия формулы (Л.1).

    Голый перебор по несущей способности выбирает пояс □40x40x3, под
    который решётки с d/D <= 0,9 в ГОСТ 30245 не существует вовсе:
    0,9·40 = 36 мм, а минимальный профиль стандарта 40x40. Поэтому пояс
    и решётка подбираются парой, а не по отдельности.
    """
    p, _rows = chelny
    r = secondary.pick_secondary(
        p, {c.name: c for c in loads.snow_cases(p)}["С1"],
        loads.wind_load(p), loads.dead_load(p),
        gamma_n_val=norms.gamma_n(p.kc_class).value)
    d_over_big = max(r.purlin.lattice.h / r.purlin.chord.h,
                     r.purlin.lattice.b / r.purlin.chord.b)
    assert d_over_big <= secondary.JOINT_BETA_MAX
    assert r.purlin.chord.h > 40, "пояс обязан подняться выше минимального"
    assert r.ok


def test_wall_rail_uses_both_planes(chelny):
    """Формула (43): ветер по Wx, вес ограждения по Wy — оба слагаемых.

    У ригеля большая сторона лежит горизонтально, вдоль ветра. Если
    сложить оба момента по одному Wx, вклад веса окажется занижен вдвое
    для □80x40.
    """
    p, _rows = chelny
    wind = loads.wind_load(p)
    prof = norms.find_profile(100, 50, 3)
    chk = secondary.check_wall_rail(
        p, wind, profile=prof, n_rail=4, cladding_q=0.009,
        gamma_n_val=1.0, grade=p.steel_grade)
    expected = (chk.m_wind * 1e6 / (prof.Wx * 1e3)
                + chk.m_dead * 1e6 / (prof.Wy * 1e3))
    assert chk.sigma == pytest.approx(expected, rel=1e-9)
    assert chk.step == pytest.approx(p.wall_h / 4)
    assert chk.ok


def test_wall_rail_load_comes_from_the_windward_wall(chelny):
    """Ветер берётся по наветренной стене — она даёт наибольшее давление."""
    p, _rows = chelny
    wind = loads.wind_load(p)
    windward = abs(wind.zone("стена наветренная").w_design)
    leeward = abs(wind.zone("стена подветренная").w_design)
    assert windward > leeward
    chk = secondary.check_wall_rail(
        p, wind, profile=norms.find_profile(100, 50, 3), n_rail=4,
        cladding_q=0.0, gamma_n_val=1.0, grade=p.steel_grade)
    q = windward * p.wall_h / 4
    assert chk.m_wind == pytest.approx(q * p.bay ** 2 / 8, rel=1e-9)


def test_purlin_mass_matches_the_estimate_in_the_input(chelny):
    """Оценка прогонов 0,100 кПа оказалась точной — в отличие от фермы.

    Считаем фактическую погонную массу и приводим к 1 м² поверхности:
    11 рядов по 20 м. Расхождение с оценкой в пределах пары процентов,
    то есть по этой позиции итерация собственного веса уже сошлась.
    """
    p, rows = chelny
    worst = max(rows, key=lambda r: max(r.q_down, r.q_up))
    chk = secondary.check_purlin(
        p, worst, chord=norms.find_profile(60, 40, 3),
        lattice=norms.find_profile(40, 40, 3), height=0.300, lat_step=0.500,
        n_lat=11, gamma_n_val=norms.gamma_n(p.kc_class).value,
        grade=p.steel_grade)

    total_kg = 11 * p.length * chk.mass_per_m
    q_kpa = total_kg / (p.arc_length * p.length) * 9.81 / 1000
    estimate = next(it.q for it in p.roof if "рогон" in it.name)
    assert q_kpa == pytest.approx(estimate, rel=0.05)
