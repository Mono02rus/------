"""Продольная схема: ветер на торец и связевые блоки.

3D-модели у проекта нет — `anastruct` плоский, — поэтому продольное
направление считается замкнутыми формулами. Проверять их надо тем же
способом, каким инженер проверил бы на бумаге: арифметикой на числах.
"""

import math

import pytest

from angar import bracing, loads, norms

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def chelny():
    return loads.read_input(INPUT)


def test_end_wall_area_is_wall_plus_circular_segment(chelny):
    """Площадь торца: прямоугольник стены плюс сегмент свода."""
    p = chelny
    g = p.geometry
    theta = 2 * math.radians(g.alpha_max)
    segment = g.radius ** 2 / 2 * (theta - math.sin(theta))
    w = bracing.end_wall_wind(p)
    assert w.area == pytest.approx(p.wall_h * p.span + segment, rel=1e-9)
    assert w.area == pytest.approx(85.2, abs=0.3)
    # сегмент — заметная часть торца, отбросить его нельзя
    assert segment / w.area > 0.25


def test_drag_sums_windward_and_leeward(chelny):
    """Торцы работают одновременно: ce = 0,8 + |−0,5| = 1,3 по табл. В.2."""
    w = bracing.end_wall_wind(chelny)
    assert w.ce_sum == pytest.approx(1.3)
    assert norms.aero_wall_ce("D").value == 0.8
    assert norms.aero_wall_ce("E").value == -0.5


def test_equivalent_height_uses_the_span_for_longitudinal_wind(chelny):
    """При ветре ВДОЛЬ здания перпендикулярный размер — пролёт, не длина.

    П. 11.1.5 определяет `d` как размер, перпендикулярный потоку.
    Подставить длину (20 м вместо 12 м) — занизить ze и вместе с ним
    ветровое давление.
    """
    p = chelny
    h = p.wind_reference_height
    ze_along = norms.equivalent_height(z=h, h=h, d=p.span)
    ze_across = norms.equivalent_height(z=h, h=h, d=p.length)
    assert ze_along >= ze_across
    assert f"{ze_along:.2f}" in bracing.end_wall_wind(p).source


def test_half_the_force_goes_up(chelny):
    """Торцевой фахверк разрезной: половина силы вниз, половина в связи."""
    w = bracing.end_wall_wind(chelny)
    assert w.force_roof == pytest.approx(w.force_total / 2)
    assert w.force_total == pytest.approx(w.w_design * w.area, rel=1e-9)


def test_braces_pass_strength_with_a_wide_margin(chelny):
    """Ø20 на растяжение проходит: усилия в связях невелики."""
    p = chelny
    r = bracing.check_bracing(p, diameter=0.020, blocks=2, gamma_n_val=1.0,
                              grade=p.steel_grade)
    assert r.ok
    for b in (r.roof_brace, r.column_brace):
        assert b.ratio < 0.5
        assert b.force > 0


def test_braces_fail_slenderness_and_need_turnbuckles(chelny):
    """Гибкость тяжа Ø20 длиной 7 м — около 1400 при пределе 400.

    Это не мелочь и не повод занизить проверку: без предварительного
    напряжения (примечание 3 к табл. 33) такие связи табл. 33 не
    проходят ни при какой позиции. Движок обязан показать оба числа, а
    решение о талрепах принимает инженер.
    """
    p = chelny
    r = bracing.check_bracing(p, diameter=0.020, blocks=2, gamma_n_val=1.0,
                              grade=p.steel_grade)
    for b in (r.roof_brace, r.column_brace):
        assert b.slenderness > 1000
        assert b.slenderness_limit == 400.0
        assert b.needs_pretension
        assert not b.slenderness_ok
    # прочность при этом в норме — флаги разведены намеренно
    assert r.ok


def test_brace_slenderness_is_geometric_and_matches_d_over_4(chelny):
    """Радиус инерции круга i = d/4 — тождество, а не таблица."""
    p = chelny
    r = bracing.check_bracing(p, diameter=0.020, blocks=2, gamma_n_val=1.0,
                              grade=p.steel_grade)
    b = r.column_brace
    assert b.length == pytest.approx(math.hypot(p.bay, p.wall_h))
    assert b.slenderness == pytest.approx(b.length / (0.020 / 4), rel=1e-9)


def test_more_blocks_share_the_force(chelny):
    """Сила делится между связевыми блоками поровну."""
    p = chelny
    two = bracing.check_bracing(p, diameter=0.020, blocks=2, gamma_n_val=1.0,
                                grade=p.steel_grade)
    four = bracing.check_bracing(p, diameter=0.020, blocks=4, gamma_n_val=1.0,
                                 grade=p.steel_grade)
    assert four.column_brace.force == pytest.approx(
        two.column_brace.force / 2, rel=1e-9)
