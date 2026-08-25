"""Проверка коэффициентов формы снеговой нагрузки по СП 20, п. Б.2.

Контрольные значения берутся прямой подстановкой в формулу (Б.1),
прочитанную с рисунка Б.2 в sources/sp20-13330-2016.pdf, стр. 45.
Никаких запомненных таблиц.
"""

import math

import pytest

from angar.norms import (ALPHA_ZERO, OutOfScope, VaultGeometry, mu1, mu2,
                         mu2_at, mu2_circular_nodes)


def test_mu1_formula_endpoints():
    """mu_1 = cos(1,5a): в коньке 1,0, обнуляется при a >= 60 град."""
    assert mu1(0.0) == pytest.approx(1.0)
    assert mu1(30.0) == pytest.approx(math.cos(math.radians(45.0)))
    assert mu1(60.0) == 0.0
    assert mu1(75.0) == 0.0


def test_mu2_formula_endpoints():
    """mu_2 = 2*sin(3a): максимум 2,0 при a = 30 град, ноль при a = 60."""
    assert mu2(0.0) == pytest.approx(0.0, abs=1e-12)
    assert mu2(30.0) == pytest.approx(2.0)
    assert mu2(60.0) == 0.0
    # Формула и правило обнуления при 60 град дают один результат — норма
    # сама по себе непротиворечива в этой точке
    assert 2.0 * math.sin(math.radians(180.0)) == pytest.approx(0.0, abs=1e-12)


def test_mu2_peak_is_at_30_deg():
    """Максимум mu_2 — ровно 2,0, и он достигается при a = 30 град."""
    sampled = max(mu2(a / 10) for a in range(0, 600))
    assert sampled == pytest.approx(2.0, rel=1e-4)


def test_chelny_arch_geometry():
    """Арка отчёта 12 x 3 м: R = 7,5 м, уклон в пяте 53,13 град."""
    g = VaultGeometry(span=12000.0, rise=3000.0)
    assert g.radius == pytest.approx(7500.0)
    assert g.alpha_max == pytest.approx(53.130, abs=0.01)
    # До 60 град дуга не доходит — обнуления mu на покрытии не происходит
    assert g.alpha_max < ALPHA_ZERO


def test_chelny_mu_values_against_report():
    """Проверенные mu против принятых в отчёте ред. 2.

    Отчёт принял mu = 1,8 экстраполяцией с пометкой [Не проверено].
    Норма даёт 2,0. Тест фиксирует расхождение, чтобы оно не потерялось.
    """
    g = VaultGeometry(span=12000.0, rise=3000.0)

    assert mu2(30.0) == pytest.approx(2.0)
    assert mu2(30.0) > 1.8
    assert mu2(30.0) / 1.8 == pytest.approx(1.111, abs=0.001)

    # mu_2 в пяте: 2*sin(3*53,13) = 2*sin(159,4)
    assert mu2(g.alpha_max) == pytest.approx(
        2.0 * math.sin(math.radians(3 * g.alpha_max)), rel=1e-9)
    assert mu2(g.alpha_max) == pytest.approx(0.702, abs=0.002)


def test_peak_position_is_in_the_quarter():
    """Точка a = 30 град лежит на 2,25 м от пяты — «в четверти» отчёта."""
    g = VaultGeometry(span=12000.0, rise=3000.0)
    x = g.x_at_alpha(30.0)
    assert x == pytest.approx(2250.0, abs=1.0)
    assert x / g.span == pytest.approx(0.1875, abs=0.001)


def test_node_b_absent_when_arch_does_not_reach_60():
    """Пологая дуга: точки B (a = 60 град) на покрытии нет."""
    g = VaultGeometry(span=12000.0, rise=3000.0)
    nodes = mu2_circular_nodes(g)
    xs = [x for x, _ in nodes]
    assert xs == sorted(xs)
    assert len(nodes) == 3          # C (пята), A (30 град), конёк
    with pytest.raises(OutOfScope):
        g.x_at_alpha(60.0)


def test_node_b_present_for_steep_vault():
    """Полуциркульный свод: пята под 90 град, точка B появляется."""
    g = VaultGeometry(span=12000.0, rise=6000.0)
    assert g.radius == pytest.approx(6000.0)
    assert g.alpha_max == pytest.approx(90.0, abs=0.01)
    nodes = mu2_circular_nodes(g)
    assert len(nodes) == 4          # C, B, A, конёк
    # В пяте уклон 90 град — mu обнулён, снег не держится
    assert nodes[0][1] == 0.0


def test_mu2_profile_is_symmetric_and_interpolated():
    """Эпюра mu_2 зеркальна относительно конька и линейна между узлами."""
    g = VaultGeometry(span=12000.0, rise=3000.0)
    assert mu2_at(g, 2250.0) == pytest.approx(2.0)
    assert mu2_at(g, 9750.0) == pytest.approx(2.0)      # зеркало
    assert mu2_at(g, 0.0) == pytest.approx(mu2_at(g, 12000.0))
    assert mu2_at(g, 6000.0) == pytest.approx(0.0, abs=1e-12)
    # середина между пятой и точкой A — среднее арифметическое узлов
    mid = (mu2_at(g, 0.0) + mu2_at(g, 2250.0)) / 2
    assert mu2_at(g, 1125.0) == pytest.approx(mid, rel=1e-9)
