"""Фундаменты: ориентировочные размеры подошвы по СП 22.

Всё в этом модуле стоит на УСЛОВНОМ `R0`, а п. Б.1 СП 22 разрешает
значения прил. Б только «для предварительного определения размеров
фундаментов». Тесты держат арифметику и границы применимости, но не
могут сделать прикидку проектом — изысканий нет.
"""

import pytest

from angar import foundation, loads, norms, pipeline, run as run_mod

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def chelny():
    p = loads.read_input(INPUT)
    s, _results, _picked = run_mod.iterate(p)
    return p, s, pipeline.run_serviceability(p, s)


def test_serviceability_run_drops_gamma_f(chelny):
    """Нормативные усилия обязаны быть меньше расчётных — на γf.

    П. 5.6.26 СП 22 требует давление под подошвой «при нагрузках,
    принимаемых для расчёта оснований по деформациям». Подставить туда
    расчётные — завысить фундамент примерно на треть.
    """
    p, s, serv = chelny
    design = {r.name: r for r in pipeline.run_all(p, s)}
    for r in serv:
        base = design[r.name.replace(" (норм.)", "")]
        assert r.reaction_v < base.reaction_v
        assert all(x.limit_state == 2 for x in serv)


def test_r_recalculated_from_r0_by_formula_b1(chelny):
    """Формула (Б.1)/(Б.2): R0 задан для b0 = 1 м и d0 = 2 м."""
    p, _s, _serv = chelny
    # при b = 1 и d = 2 пересчёт обязан вернуть сам R0
    same = foundation.soil_resistance(200.0, 1.0, 2.0, soil="суглинок")
    assert same.value == pytest.approx(200.0)
    # шире подошва — больше R (k1 = 0,05 для суглинка)
    wider = foundation.soil_resistance(200.0, 2.0, 2.0, soil="суглинок")
    assert wider.value == pytest.approx(200.0 * (1 + 0.05 * 1.0))
    # глубже заложение — тоже больше (k2 = 0,2)
    deeper = foundation.soil_resistance(200.0, 1.0, 3.0, soil="суглинок")
    assert deeper.value == pytest.approx(200.0 + 0.2 * 18.0 * 1.0)


def test_unknown_soil_is_refused():
    with pytest.raises(norms.OutOfScope, match="грунт"):
        foundation.soil_resistance(200.0, 1.5, 2.0, soil="торф")


def test_footing_of_chelny_passes_without_uplift(chelny):
    """Подошва 1,8 м проходит, краевого отрыва нет: e < b/6."""
    p, _s, serv = chelny
    worst, all_checks = foundation.pick_footing(
        p, serv, r0=p.soil_r0, soil=p.soil_kind, depth=p.foundation_depth,
        gamma_soil=p.soil_gamma)
    assert worst.width == pytest.approx(1.8, abs=0.05)
    assert worst.ok and not worst.uplift
    assert worst.eccentricity < worst.width / 6
    assert all(c.ok for c in all_checks)


def test_edge_pressure_limit_is_one_and_a_bit(chelny):
    """П. 5.6.26: краевое давление не более 1,2R, среднее не более R."""
    p, _s, serv = chelny
    worst, _ = foundation.pick_footing(
        p, serv, r0=p.soil_r0, soil=p.soil_kind, depth=p.foundation_depth,
        gamma_soil=p.soil_gamma)
    assert worst.p_mean <= worst.r
    assert worst.p_max <= 1.2 * worst.r
    assert worst.p_max > worst.p_mean, "момент обязан давать неравномерность"


def test_wind_combination_governs_the_footing(chelny):
    """Фундамент определяет не то же сочетание, что стойку.

    Стойку определяет РСН-5 (отрыв покрытия), а подошву — РСН-4, где
    вертикальная нагрузка ещё велика, а момент от ветра уже большой.
    Именно поэтому перебор гоняет ВСЕ сочетания, а не одно «на глаз».
    """
    p, _s, serv = chelny
    worst, _ = foundation.pick_footing(
        p, serv, r0=p.soil_r0, soil=p.soil_kind, depth=p.foundation_depth,
        gamma_soil=p.soil_gamma)
    assert "РСН-4" in worst.combination


def test_weak_soil_needs_a_bigger_footing(chelny):
    """Слабее грунт — больше подошва; при совсем слабом движок падает."""
    p, _s, serv = chelny
    kw = dict(soil=p.soil_kind, depth=p.foundation_depth,
              gamma_soil=p.soil_gamma)
    strong, _ = foundation.pick_footing(p, serv, r0=300.0, **kw)
    weak, _ = foundation.pick_footing(p, serv, r0=100.0, **kw)
    assert weak.width >= strong.width
    with pytest.raises(norms.OutOfScope, match="подошва свыше"):
        foundation.pick_footing(p, serv, r0=1.0, **kw)
