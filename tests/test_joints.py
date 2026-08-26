"""Узлы ферм из ГСП: продавливание стенки пояса по прил. Л СП 16.2011.

Формулы сняты с рендера страниц 210-211 — текстовый слой издания съел
все обозначения. Поэтому тесты здесь воспроизводят формулу на числах
руками: если расшифровка символов ошибочна, ручной счёт разойдётся.

ВТОРАЯ ОПОРА — независимая методика: ТКП EN 1993-1-8, табл. 7.12. Она
уже окупилась: с перепутанным знаком усилия в раскосе сжатый раскос
получал бонус γd = 1,2, предназначенный растянутому, и методики
расходились в 1,43 раза. После исправления — 1,19, то есть обычный
разброс между кодами.
"""

import math

import pytest

from angar import joints, loads, norms, run as run_mod

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def chelny():
    p = loads.read_input(INPUT)
    s, _results, picked = run_mod.iterate(p)
    return p, s, picked


def _joint(p, s, picked, gap: float) -> joints.JointCheck:
    d_panel = p.arc_length / s.n_panel
    alpha = math.degrees(math.atan(s.truss_h / d_panel))
    return joints.punching(
        s.chord, s.lattice,
        n_brace=-picked.forces["решётка"].n_compression_max,
        alpha_deg=alpha, gap=gap,
        chord_force=-picked.forces["пояс"].n_compression_max,
        ry_chord=norms.steel_resistance(p.steel_grade, s.chord.t).Ry,
        ry_lattice=norms.steel_resistance(p.steel_grade, s.lattice.t).Ry)


def test_formula_l1_reproduced_by_hand(chelny):
    """Левая часть (Л.1) считается вручную на числах и обязана совпасть."""
    p, s, picked = chelny
    gap = 30.0
    j = _joint(p, s, picked, gap)

    d, d_b = s.lattice.b, s.lattice.h
    big_d, t = s.chord.b, s.chord.t
    d_panel = p.arc_length / s.n_panel
    alpha = math.atan(s.truss_h / d_panel)
    n = picked.forces["решётка"].n_compression_max * 1e3
    ry = norms.steel_resistance(p.steel_grade, s.chord.t).Ry

    b = d_b / math.sin(alpha)
    g = gap / 2
    f = (big_d - d) / 2
    assert j.b == pytest.approx(b) and j.f == pytest.approx(f)
    assert j.gap_ratio == pytest.approx(g / b)

    expected = (n * (0.4 + 1.8 * g / b) * f * math.sin(alpha)) / (
        1.0 * j.gamma_d * j.gamma_D * ry * t ** 2
        * (b + g + math.sqrt(2 * big_d * f)))
    assert j.ratio == pytest.approx(expected, rel=1e-9)
    assert j.formula == "(Л.1)"


def test_gap_switches_the_formula(chelny):
    """При g/b > 0,25 работает (Л.2), а не (Л.1) — это граница из нормы."""
    p, s, picked = chelny
    narrow = _joint(p, s, picked, 30.0)
    wide = _joint(p, s, picked, 40.0)
    assert narrow.gap_ratio <= joints.GAP_RATIO_MAX
    assert wide.gap_ratio > joints.GAP_RATIO_MAX
    assert narrow.formula == "(Л.1)" and wide.formula == "(Л.2)"
    # (Л.2) зазора не содержит вовсе, поэтому дальше он на неё не влияет
    assert _joint(p, s, picked, 60.0).ratio == pytest.approx(wide.ratio)


def test_gamma_D_penalises_a_compressed_chord(chelny):
    """γD = 1,5 − |F|/(A·Ry) при сжатии в поясе и загрузке свыше 0,5."""
    p, s, picked = chelny
    j = _joint(p, s, picked, 30.0)
    ry = norms.steel_resistance(p.steel_grade, s.chord.t).Ry
    util = picked.forces["пояс"].n_compression_max * 1e3 / (
        s.chord.A * 1e2 * ry)
    assert util > 0.5
    assert j.gamma_D == pytest.approx(1.5 - util, rel=1e-9)
    assert j.gamma_D < 1.0, "сжатый пояс ослабляет узел, а не усиливает"


def test_beta_outside_the_range_is_refused():
    """d/D > 0,9 — вне области действия (Л.1) и (Л.2), движок падает."""
    chord = norms.find_profile(50, 50, 3)
    with pytest.raises(norms.OutOfScope, match="d/D"):
        joints.punching(chord, chord, n_brace=10.0, alpha_deg=31.0, gap=20.0,
                        chord_force=-50.0, ry_chord=240.0, ry_lattice=240.0)


def test_tension_in_the_brace_gets_the_gamma_d_bonus(chelny):
    """γd = 1,2 при растяжении, и стоит он в ЗНАМЕНАТЕЛЕ.

    То есть по букве прил. Л растянутый раскос даёт узлу на 20 %
    большую несущую способность, чем сжатый. Подать сюда модуль сжатия
    как положительное число — выдать сжатому раскосу чужую поблажку.
    """
    p, s, picked = chelny
    d_panel = p.arc_length / s.n_panel
    alpha = math.degrees(math.atan(s.truss_h / d_panel))
    kw = dict(alpha_deg=alpha, gap=30.0, chord_force=-100.0,
              ry_chord=240.0, ry_lattice=240.0)
    pulled = joints.punching(s.chord, s.lattice, n_brace=+30.0, **kw)
    pushed = joints.punching(s.chord, s.lattice, n_brace=-30.0, **kw)
    assert pulled.gamma_d == 1.2 and pushed.gamma_d == 1.0
    assert pulled.ratio == pytest.approx(pushed.ratio / 1.2, rel=1e-9)


def test_chelny_joint_passes_with_margin(chelny):
    """Узел объекта проходит: пояс □50x50x3, раскос □40x40x3, зазор 30 мм."""
    p, s, picked = chelny
    j = _joint(p, s, picked, 30.0)
    assert j.ok
    assert j.beta == pytest.approx(0.8)
    assert j.ratio < 0.5 and j.lattice_ratio < 0.5


# --------------------------------------------------------------------------
# Вторая опора: независимая методика EN 1993-1-8
# --------------------------------------------------------------------------


def test_sp_and_en_agree_within_the_inter_code_spread(chelny):
    """Предельное усилие по СП и по EN обязаны быть одного порядка.

    Точного совпадения быть не может: коды разные, модели разрушения и
    коэффициенты запаса тоже. Но расхождение свыше полутора раз почти
    наверняка означает ошибку в расшифровке формулы, а не разницу
    методик — так и было поймано перепутанное направление знака.
    """
    p, s, picked = chelny
    alpha = math.degrees(math.atan(s.truss_h / (p.arc_length / s.n_panel)))
    steel = norms.steel_resistance(p.steel_grade, s.chord.t)
    n_lat = picked.forces["решётка"].n_compression_max
    n_chord = picked.forces["пояс"].n_compression_max

    j = _joint(p, s, picked, 30.0)
    limit_sp = n_lat / j.ratio
    limit_en = joints.en_chord_face_capacity(
        s.chord, s.lattice, alpha_deg=alpha, chord_force=-n_chord,
        fy_chord=steel.Ryn)

    assert 0.7 < limit_sp / limit_en < 1.5, (
        f"СП {limit_sp:.1f} кН против EN {limit_en:.1f} кН — расхождение "
        f"{limit_sp / limit_en:.2f}, проверить расшифровку (Л.1)")
    # на объекте Челнов зафиксировано конкретное отношение
    assert limit_sp / limit_en == pytest.approx(1.19, abs=0.03)


def test_en_penalises_a_compressed_chord_too():
    """k_n в EN — аналог γD в СП: сжатый пояс снижает несущую способность."""
    chord = norms.find_profile(50, 50, 3.5)
    lat = norms.find_profile(40, 40, 3)
    kw = dict(alpha_deg=31.1, fy_chord=245.0)
    free = joints.en_chord_face_capacity(chord, lat, chord_force=0.0, **kw)
    loaded = joints.en_chord_face_capacity(chord, lat, chord_force=-120.0, **kw)
    assert loaded < free
