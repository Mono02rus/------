"""Аэродинамика сводчатого покрытия: рисунок В.5 СП 20.

Рисунок — скан, значений в тексте нет, поэтому кривые сняты по пикселям
и сверены по двум независимым копиям СП 20 (Изм. 1-6 и Изм. 1-3, разные
издатели, разное разрешение). Расхождение копий не превысило 0,01.

Тесты фиксируют не только числа, но и три особенности рисунка, каждую из
которых легко потерять при пересказе:

1. Полки ce1 = 0,8 и ce2 = -1,2 начинаются ровно при f/l = 0,5.
2. При 0,2 <= f/l <= 0,3 коэффициент ce1 имеет ДВА значения разного
   знака — примечание к рисунку.
3. Высота для ze и v — это h = h1 + 0,7f, а не отметка конька.
"""

import csv

import pytest

from angar.norms import (AERO_VAULT_SOURCE, CE3_VAULT, DATA, OutOfScope,
                         aero_vault_ce1, aero_vault_ce2,
                         vault_reference_height)

TOL = 0.02      # цена снятия значения с графика


def test_every_row_has_a_source():
    with (DATA / "sp20_aero_vault.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows:
        assert "рис. В.5" in r["source"]
        assert "Изм. 1-6" in r["source"]


def test_source_admits_the_reading_is_from_a_picture():
    """Ссылка обязана говорить, что значение снято с изображения."""
    assert "снято с изображения" in AERO_VAULT_SOURCE
    assert "двум независимым копиям" in AERO_VAULT_SOURCE


def test_ce1_for_zero_wall_is_a_straight_line_through_origin():
    """Кривая ce1(h1 = 0) — прямая ce = 1,6*(f/l) до полки 0,8."""
    for f_l in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        got = aero_vault_ce1(f_l, h1_over_l=0.0)
        assert len(got) == 1
        assert got[0].value == pytest.approx(1.6 * f_l, abs=TOL)


def test_ce1_plateau_starts_at_half():
    assert aero_vault_ce1(0.55, h1_over_l=0.0)[0].value == pytest.approx(0.8,
                                                                        abs=TOL)


def test_ce2_is_a_straight_line_independent_of_wall_height():
    """ce2 = -0,7 - f/l до полки -1,2 при f/l = 0,5."""
    for f_l in (0.05, 0.2, 0.3, 0.5):
        assert aero_vault_ce2(f_l).value == pytest.approx(-0.7 - f_l, abs=TOL)
    assert aero_vault_ce2(0.58).value == pytest.approx(-1.2, abs=TOL)


def test_ce3_is_constant():
    """ce3 подписан прямо на схеме числом, кривой для него нет."""
    assert CE3_VAULT.value == -0.4


def test_dual_values_in_the_marked_zone():
    """Примечание к рисунку: при 0,2 <= f/l <= 0,3 и h1/l >= 0,5 — два ce1."""
    got = aero_vault_ce1(0.25, h1_over_l=0.6)
    assert len(got) == 2
    upper, lower = got[0].value, got[1].value
    assert upper == pytest.approx(2.0 / 3 * 0.2, abs=TOL)   # (8/3)*(0,25-0,2)
    assert lower == pytest.approx(-0.76, abs=TOL)
    assert upper > 0 > lower, "знак ce1 в этой зоне меняется — обе ветви нужны"


def test_dual_zone_edges_match_the_figure():
    """На границах зоны: при 0,2 ветви -1,2 и 0,0; при 0,3 — -0,32 и +0,267."""
    at_020 = [v.value for v in aero_vault_ce1(0.20, h1_over_l=0.5)]
    at_030 = [v.value for v in aero_vault_ce1(0.30, h1_over_l=0.5)]
    assert sorted(at_020) == pytest.approx([-1.2, 0.0], abs=TOL)
    assert sorted(at_030) == pytest.approx([-0.32, 0.267], abs=TOL)


def test_single_value_outside_the_dual_zone():
    """Ниже 0,2 остаётся только отрицательная ветвь, выше 0,3 — только верхняя."""
    below = aero_vault_ce1(0.15, h1_over_l=0.5)
    above = aero_vault_ce1(0.40, h1_over_l=0.5)
    assert len(below) == 1 and below[0].value == pytest.approx(-1.2, abs=TOL)
    assert len(above) == 1
    assert above[0].value == pytest.approx(8.0 / 3 * (0.40 - 0.20), abs=TOL)


def test_descending_branch_reaches_the_plateau_near_0104():
    """Спуск -0,71 - 4,7*(f/l) выходит на -1,2 около f/l = 0,104."""
    assert aero_vault_ce1(0.06, h1_over_l=0.5)[0].value == pytest.approx(
        -0.71 - 4.7 * 0.06, abs=TOL)
    assert aero_vault_ce1(0.11, h1_over_l=0.5)[0].value == pytest.approx(
        -1.2, abs=TOL)


def test_intermediate_wall_height_is_interpolated_and_says_so():
    """Ангар 12 x 20 м, стена 5 м: h1/l = 0,42 — между кривыми рисунка."""
    got = aero_vault_ce1(0.25, h1_over_l=5.0 / 12.0)
    assert len(got) == 2
    assert all("[Вывод]" in v.source for v in got)
    # обе ветви лежат между кривой h1 = 0 (0,4) и кривой h1/l >= 0,5
    flat = aero_vault_ce1(0.25, h1_over_l=0.0)[0].value
    assert got[1].value < got[0].value < flat


def test_interpolation_degenerates_to_the_flat_curve():
    """При h1/l -> 0 интерполяция обязана сойтись к кривой h1 = 0."""
    flat = aero_vault_ce1(0.25, h1_over_l=0.0)[0].value
    near = aero_vault_ce1(0.25, h1_over_l=1e-6)
    assert all(v.value == pytest.approx(flat, abs=1e-4) for v in near)


def test_out_of_figure_range_is_rejected():
    with pytest.raises(OutOfScope):
        aero_vault_ce1(0.03, h1_over_l=0.0)      # рисунок начинается с 0,05
    with pytest.raises(OutOfScope):
        aero_vault_ce2(0.7)
    with pytest.raises(OutOfScope):
        aero_vault_ce1(0.25, h1_over_l=-0.1)


def test_reference_height_uses_seven_tenths_of_the_rise():
    """h = h1 + 0,7f — прямое указание п. В.1.3, не отметка конька."""
    assert vault_reference_height(h1=5.0, rise=3.0) == pytest.approx(7.1)
    assert vault_reference_height(h1=0.0, rise=3.0) == pytest.approx(2.1)
