"""Проверка FE-солвера на замкнутых решениях.

Это НЕ эталоны из справочника (те лежат в test_etalon_*.py и требуют
источника в sources/). Здесь — задачи, решение которых выводится
аналитически и потому не зависит ни от чьей памяти:

1. Однопролётная балка под равномерной нагрузкой: M = qL²/8, f = 5qL⁴/(384EI).
2. Двухшарнирная параболическая арка под равномерной нагрузкой:
   H = qL²/(8f) и M(x) = 0 по всей длине.

   Вывод второго: M(x) = M_балки − H·y(x), где для параболы
   y = 4f·x(L−x)/L², а M_балки = q·x(L−x)/2. Подстановка H = qL²/(8f)
   даёт H·y = q·x(L−x)/2 = M_балки, то есть M ≡ 0. Равенство точное
   при пренебрежении осевой деформацией (EA → ∞).

3. Круговая ось при той же нагрузке момент НЕ обнуляет — обратная
   проверка, что солвер считает, а не возвращает заготовку. Заодно
   объяснение момента 8,6 кН·м «от отличия круга от параболы» в
   отчёте ред. 2: круговая ось не совпадает с кривой давления.

Грабля anastruct, стоившая отладки и потому закреплённая тестом
`test_load_direction_trap`: ни один из режимов `direction` не задаёт
снег напрямую.

  direction="element" — перпендикулярно элементу, q на длину элемента.
      Сумма вертикальных реакций выходит верная (q·L), но нагрузка
      наклонена вместе с сечением и распор занижается (47,3 вместо 60).
  direction="y"       — вертикально, но q по-прежнему на длину элемента.
      Для дуги 13,77 м при пролёте 12 м это перегруз на 14,8 %.

Снег по СП 20 — вертикальная нагрузка на горизонтальную проекцию.
Правильно: direction="y" с поэлементным q·cos(α), где α — уклон
элемента. Тогда q_элем·ds = q·dx. Так делает `_arch`.
"""

import math

import pytest
from anastruct import SystemElements

# Конкретные значения не важны — важно, что EI одинаков во всех элементах.
E = 2.1e8       # кН/м²  (210 ГПа)
I = 1.0e-4      # м⁴
A = 1.0e-2      # м²
EI = E * I
EA = E * A


def _max_moment(ss: SystemElements) -> float:
    """Наибольший по модулю изгибающий момент в системе, кН·м."""
    return max(max(abs(e["Mmax"]), abs(e["Mmin"]))
               for e in ss.get_element_results())


def _arch(shape, span, n, q, ea):
    """Двухшарнирная арка по заданной оси под вертикальной нагрузкой
    на горизонтальную проекцию (снеговая схема)."""
    ss = SystemElements(EA=ea, EI=EI)
    for i in range(n):
        x1, x2 = span * i / n, span * (i + 1) / n
        ss.add_element([[x1, shape(x1)], [x2, shape(x2)]])
    ss.add_support_hinged(1)
    ss.add_support_hinged(n + 1)
    for i in range(1, n + 1):
        el = ss.element_map[i]
        cos_a = abs(el.vertex_2.x - el.vertex_1.x) / el.l
        ss.q_load(q=-q * cos_a, element_id=i, direction="y")
    ss.solve()
    return ss


def test_beam_udl_moment_and_deflection():
    """Балка на двух опорах, q по всей длине."""
    L, q, n = 10.0, 10.0, 40

    ss = SystemElements(EA=EA, EI=EI)
    for i in range(n):
        ss.add_element([[L * i / n, 0.0], [L * (i + 1) / n, 0.0]])
    ss.add_support_hinged(1)
    ss.add_support_roll(n + 1)
    ss.q_load(q=-q, element_id=list(range(1, n + 1)), direction="y")
    ss.solve()

    f_max = max(abs(d["uy"]) for d in ss.get_node_displacements())

    assert _max_moment(ss) == pytest.approx(q * L ** 2 / 8, rel=0.01)
    assert f_max == pytest.approx(5 * q * L ** 4 / (384 * EI), rel=0.01)
    assert abs(ss.get_node_results_system(node_id=1)["Fy"]) == pytest.approx(
        q * L / 2, rel=0.01)


def test_two_hinged_parabolic_arch_thrust_and_zero_moment():
    """Параболическая арка — кривая давления под равномерной нагрузкой.

    Распор обязан совпасть с qL²/(8f), момент — обнулиться.
    Проверка ловит и ошибку знака нагрузки, и неверную схему опирания.
    """
    L, f, q, n = 12.0, 3.0, 10.0, 60

    ss = _arch(lambda x: 4 * f * x * (L - x) / L ** 2, L, n, q, EA * 1e4)

    h_calc = abs(ss.get_node_results_system(node_id=1)["Fx"])
    assert h_calc == pytest.approx(q * L ** 2 / (8 * f), rel=0.02)
    # Остаток — только от кусочно-линейной аппроксимации параболы
    assert _max_moment(ss) < 0.01 * q * L ** 2 / 8


def test_load_direction_trap():
    """Закрепление граблей: наивные режимы direction дают неверный распор.

    Тест намеренно фиксирует ошибочные значения. Если новая версия
    anastruct поменяет семантику — он покраснеет, и это надо заметить,
    а не молча получить другой расчёт.
    """
    L, f, q, n = 12.0, 3.0, 10.0, 60
    h_theory = q * L ** 2 / (8 * f)

    def naive(direction):
        ss = SystemElements(EA=EA * 1e4, EI=EI)
        for i in range(n):
            x1, x2 = L * i / n, L * (i + 1) / n
            ss.add_element([[x1, 4 * f * x1 * (L - x1) / L ** 2],
                            [x2, 4 * f * x2 * (L - x2) / L ** 2]])
        ss.add_support_hinged(1)
        ss.add_support_hinged(n + 1)
        ss.q_load(q=-q, element_id=list(range(1, n + 1)), direction=direction)
        ss.solve()
        n1, n2 = (ss.get_node_results_system(node_id=i) for i in (1, n + 1))
        return abs(n1["Fx"]), abs(n1["Fy"]) + abs(n2["Fy"])

    h_y, v_y = naive("y")
    h_el, v_el = naive("element")

    # "y" грузит по длине дуги — перегруз ровно в отношении дуга/пролёт
    assert v_y == pytest.approx(q * 13.773, rel=0.01)
    assert h_y == pytest.approx(65.3, rel=0.01)
    assert h_y > h_theory
    # "element" даёт верную сумму V, но наклонённую нагрузку и низкий распор
    assert v_el == pytest.approx(q * L, rel=0.01)
    assert h_el == pytest.approx(47.3, rel=0.01)
    assert h_el < h_theory


def test_circular_arch_keeps_residual_moment():
    """Круговая ось момент не обнуляет — обратная проверка к предыдущей."""
    L, f, q, n = 12.0, 3.0, 10.0, 60
    R = (L ** 2 / 4 + f ** 2) / (2 * f)

    ss = _arch(lambda x: math.sqrt(R ** 2 - (x - L / 2) ** 2) - (R - f),
               L, n, q, EA * 1e4)

    assert _max_moment(ss) > 0.02 * q * L ** 2 / 8
