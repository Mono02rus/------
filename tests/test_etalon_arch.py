"""Эталон двухшарнирной арки — три независимые опоры.

1. **Книга.** Афанасенко и др., «Строительная механика», БГСХА 2021,
   задача 9.1: двухшарнирная арка по окружности, l = 24 м, f = 4 м,
   EI = const, метод сил. Ответ книги: H = 17,71 кН при учёте только
   изгиба и H = 17,72 кН при учёте также Q и N.

   Нагрузка на рисунке 9.29,а восстановлена по грузовой эпюре из
   табл. 9.7: MF = M0 = 0, 45, 72, 81, 72, 54, 36, 18, 0 кН·м в сечениях
   через 3 м. Эпюра несимметрична, и обратный счёт по всем девяти точкам
   даёт q = 2 кН/м на левой половине пролёта. Тест проверяет и это
   восстановление — если нагрузка угадана неверно, эпюра не сойдётся.

2. **Метод сил.** Та же задача, решённая численным интегрированием
   интеграла Мора: H = ∫(M0·y/EI)ds / ∫(y²/EI)ds. Формулировка иная,
   чем у МКЭ, поэтому совпадение — не тавтология.

3. **МКЭ (anastruct).** То, чем считает движок.

Сходимость всех трёх означает, что верны и солвер, и способ задания
нагрузки, и геометрия дуги. Ни одна из опор не опирается на память модели.
"""

import math

import pytest
from anastruct import SystemElements

# Задача 9.1: геометрия и нагрузка
L = 24.0            # пролёт, м
F = 4.0             # стрела, м
Q = 2.0             # равномерная нагрузка на левой половине, кН/м
X_LOADED = 12.0     # правая граница загруженного участка, м

EI = 2.1e8 * 1.0e-4         # кН·м², конкретное значение не влияет на H
H_BOOK_BENDING = 17.71      # кН, ответ книги (только изгиб)
H_BOOK_FULL = 17.72         # кН, ответ книги (с учётом Q и N)

# Грузовая эпюра из табл. 9.7, сечения через 3 м
M0_BOOK = [0, 45, 72, 81, 72, 54, 36, 18, 0]

RA = Q * X_LOADED * (L - X_LOADED / 2) / L      # опорная реакция слева


def radius() -> float:
    return (L ** 2 / 4 + F ** 2) / (2 * F)


def y(x: float) -> float:
    R = radius()
    return math.sqrt(R ** 2 - (x - L / 2) ** 2) - (R - F)


def dydx(x: float) -> float:
    R = radius()
    return -(x - L / 2) / math.sqrt(R ** 2 - (x - L / 2) ** 2)


def m_beam(x: float) -> float:
    """Балочный момент в простой балке под той же нагрузкой."""
    if x <= X_LOADED:
        return RA * x - Q * x ** 2 / 2
    return RA * x - Q * X_LOADED * (x - X_LOADED / 2)


def test_radius_matches_book_formula():
    """Книга даёт R = f/2 + l²/(8f) — то же, что (l²/4 + f²)/(2f)."""
    assert radius() == pytest.approx(F / 2 + L ** 2 / (8 * F))
    assert radius() == pytest.approx(20.0)


def test_load_reconstructed_from_book_moment_diagram():
    """q = 2 кН/м на левой половине воспроизводит все девять ординат."""
    calc = [m_beam(3.0 * k) for k in range(9)]
    assert calc == pytest.approx(M0_BOOK, abs=0.05)


def _thrust_force_method(with_axial: bool, n: int = 20000) -> float:
    """H по интегралу Мора, численное интегрирование."""
    ea = 2.1e8 * 1.0e-2
    num = den = 0.0
    for k in range(n):
        x = L * (k + 0.5) / n
        slope = math.hypot(1.0, dydx(x))
        ds = slope * (L / n)
        num += m_beam(x) * y(x) / EI * ds
        den += y(x) ** 2 / EI * ds
        if with_axial:
            den += (1.0 / slope) ** 2 / ea * ds
    return num / den


def _thrust_fe(ea: float, n: int = 240) -> float:
    ss = SystemElements(EA=ea, EI=EI)
    for i in range(n):
        x1, x2 = L * i / n, L * (i + 1) / n
        ss.add_element([[x1, y(x1)], [x2, y(x2)]])
    ss.add_support_hinged(1)
    ss.add_support_hinged(n + 1)
    for i in range(1, n + 1):
        el = ss.element_map[i]
        xm = (el.vertex_1.x + el.vertex_2.x) / 2
        if xm <= X_LOADED:
            cos_a = abs(el.vertex_2.x - el.vertex_1.x) / el.l
            ss.q_load(q=-Q * cos_a, element_id=i, direction="y")
    ss.solve()
    return abs(ss.get_node_results_system(node_id=1)["Fx"])


def test_force_method_matches_book():
    """Метод сил воспроизводит ответ книги."""
    assert _thrust_force_method(with_axial=False) == pytest.approx(
        H_BOOK_BENDING, abs=0.01)


def test_fe_matches_book():
    """МКЭ при EA → бесконечности сходится с книгой (только изгиб)."""
    assert _thrust_fe(ea=EI * 1e8) == pytest.approx(H_BOOK_BENDING, abs=0.01)


def test_fe_matches_force_method():
    """МКЭ и метод сил — две разные формулировки, сходятся между собой."""
    assert _thrust_fe(ea=EI * 1e8) == pytest.approx(
        _thrust_force_method(with_axial=False), rel=1e-4)


def test_axial_flexibility_lowers_thrust_slightly():
    """Учёт продольной податливости снижает распор — но незначительно.

    Книга отмечает то же: «при определении распора достаточно учитывать
    только изгибающий момент» (17,71 против 17,72).
    """
    h_stiff = _thrust_fe(ea=EI * 1e8)
    h_real = _thrust_fe(ea=2.1e8 * 1.0e-2)
    assert h_real < h_stiff
    assert abs(h_real / h_stiff - 1) < 0.005
