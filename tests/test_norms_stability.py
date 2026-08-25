"""Устойчивость по СП 16, п. 7.1.3.

Главный тест здесь — сверка формулы (8) с таблицей Д.1. Норма даёт оба
представления одного и того же, и они обязаны совпадать. Если формула
реализована с опечаткой или таблица набита с ошибкой — тест это ловит,
и никакой памяти модели для проверки не требуется.
"""

import math

import pytest

from angar.norms import (OutOfScope, _phi_table, phi, slenderness_bar)

# Ry для С245 по СП 16 (t <= 20 мм) и E — как в п. 7.1.3
RY_C245 = 240.0
E_STEEL = 2.06e5


@pytest.mark.parametrize("stype,col", [("a", 1), ("b", 2), ("c", 3)])
def test_formula_matches_table_d1(stype, col):
    """Формула (8) воспроизводит табл. Д.1 во всех табулированных точках."""
    worst = 0.0
    for row in _phi_table():
        lb, tabulated = row[0], row[col]
        calc = phi(lb, stype).value
        worst = max(worst, abs(calc - tabulated))
        # таблица округлена до 3 знаков — допуск на округление
        assert calc == pytest.approx(tabulated, abs=0.0015), (
            f"тип {stype}, lb={lb}: формула {calc:.4f} против таблицы {tabulated}")
    assert worst < 0.0015


def test_conditional_slenderness_conversion():
    """lb = lambda*sqrt(Ry/E). Для С245 множитель около 0,0341."""
    k = math.sqrt(RY_C245 / E_STEEL)
    assert k == pytest.approx(0.03413, abs=1e-5)
    assert slenderness_bar(100.0, RY_C245) == pytest.approx(3.413, abs=0.001)


def test_phi_is_one_below_06_for_types_a_and_b():
    assert phi(0.3, "a").value == 1.0
    assert phi(0.59, "b").value == 1.0


def test_cap_applies_at_high_slenderness():
    """phi <= 7,6/lb^2 при lb свыше 3,8 (тип a)."""
    lb = 8.0
    assert phi(lb, "a").value <= 7.6 / lb ** 2 + 1e-9


def test_type_a_is_higher_than_b():
    """ГСП как тип a против принятого в ред. 2 типа b — недобор около 6 %."""
    lb = 2.0
    pa, pb = phi(lb, "a").value, phi(lb, "b").value
    assert pa > pb
    assert pa == pytest.approx(0.877, abs=0.002)
    assert pb == pytest.approx(0.826, abs=0.002)
    assert pa / pb == pytest.approx(1.062, abs=0.005)


def test_legacy_hardcoded_table_disagrees():
    """Расхождение с таблицей, захардкоженной в расчёте ред. 2.

    Та таблица индексирована ГЕОМЕТРИЧЕСКОЙ гибкостью (формат СНиП
    II-23-81*), а СП 16 — условной. Тест фиксирует величину расхождения,
    чтобы при пересчёте объекта Челнов оно не выглядело сюрпризом.
    """
    legacy = {30: 0.939, 60: 0.827, 90: 0.665, 120: 0.479}
    diffs = {}
    for lam, phi_legacy in legacy.items():
        lb = slenderness_bar(lam, RY_C245)
        phi_sp = phi(lb, "b").value          # сравниваем при том же типе b
        diffs[lam] = phi_sp / phi_legacy - 1

    # При малых гибкостях расхождение в пределах процента, при больших —
    # старая таблица ЗАВЫШАЕТ phi, то есть идёт в опасную сторону.
    assert diffs[30] == pytest.approx(+0.007, abs=0.003)
    assert diffs[90] == pytest.approx(-0.055, abs=0.005)
    assert diffs[120] == pytest.approx(-0.086, abs=0.005)
    assert diffs[120] < diffs[90] < 0

    # Пояса фермы в расчёте ред. 2 работали при lambda около 34 — там
    # расхождение меньше процента, поэтому на том объекте оно не всплыло.
    lb34 = slenderness_bar(34.0, RY_C245)
    assert abs(phi(lb34, "b").value / 0.925 - 1) < 0.035


def test_unknown_section_type_raises():
    with pytest.raises(OutOfScope):
        phi(2.0, "d")
