"""FE-модель поперечной рамы: равновесие, знаки, работа затяжки.

Проверять расчётную схему «на глаз» нельзя, поэтому здесь три уровня:

1. **Равновесие.** Сумма реакций обязана совпасть с приложенной нагрузкой
   по обеим осям. Это ловит и ошибку знака, и потерянное загружение.
2. **Сведение к известному решению.** Рама с жёсткой затяжкой и жёсткими
   стойками обязана дать тот же распор, что и двухшарнирная арка той же
   оси на неподвижных опорах — схема, уже сверенная на замкнутых решениях
   в `test_solver_sanity.py` и на эталоне справочника в `test_etalon_arch.py`.
3. **Физика затяжки.** Круглый пруток работает только на растяжение.

Отдельно закреплена грабля `anastruct`, из-за которой первый прогон был
неверным: `q_load` не складывает нагрузки, а затирает их (см. `Frame.commit`).
"""

import math

import pytest
from anastruct import SystemElements

from angar import frame, norms
from angar.loads import dead_load, read_input, snow_cases, wind_load

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def p():
    return read_input(INPUT)


@pytest.fixture(scope="module")
def s():
    return frame.Sections(
        chord=norms.find_profile(80, 80, 4),
        lattice=norms.find_profile(50, 50, 3),
        column=norms.find_profile(140, 140, 5),
        truss_h=0.700, n_panel=12, tie_diameter=0.030)


def _applied(f: frame.Frame) -> tuple[float, float]:
    """Равнодействующая накопленной нагрузки, кН."""
    fx = sum(q * f.ss.element_map[e].l for e, q in f.qx.items())
    fy = sum(q * f.ss.element_map[e].l for e, q in f.qy.items())
    return fx, fy


def _reactions(f: frame.Frame) -> tuple[float, float]:
    n1 = f.ss.find_node_id([0.0, 0.0])
    n2 = f.ss.find_node_id([f.arch_x[1], 0.0])
    rx = sum(f.ss.get_node_results_system(node_id=n)["Fx"] for n in (n1, n2))
    ry = sum(f.ss.get_node_results_system(node_id=n)["Fy"] for n in (n1, n2))
    return rx, ry


# --------------------------------------------------------------------------
# Приведённые жёсткости
# --------------------------------------------------------------------------


def test_equivalent_stiffness_is_plain_arithmetic(s):
    """EI фермы — теорема Штейнера по двум поясам, проверяется вручную."""
    a = s.chord.A * 1e-4
    i_own = s.chord.Ix * 1e-8
    expected = frame.E_KN_M2 * 2 * (i_own + a * 0.35 ** 2)
    assert s.arch_EI == pytest.approx(expected)
    assert s.arch_EA == pytest.approx(frame.E_KN_M2 * 2 * a)
    # плечо поясов даёт вклад на два порядка больше собственного момента
    assert a * 0.35 ** 2 > 50 * i_own


def test_tie_area_is_a_circle(s):
    assert s.tie_area == pytest.approx(math.pi * 0.030 ** 2 / 4)


# --------------------------------------------------------------------------
# Геометрия и знаки
# --------------------------------------------------------------------------


def test_wind_zone_bounds_match_hand_calculation(p):
    """Свод 12 x 3 м достигает 0,7f при x = 6 +- sqrt(R^2-(R-0,3f)^2)."""
    r, f = 7.5, 3.0
    half = math.sqrt(r ** 2 - (r - 0.3 * f) ** 2)
    x1, x2 = frame.wind_zone_bounds(p.geometry)
    assert x1 == pytest.approx(6.0 - half)
    assert x2 == pytest.approx(6.0 + half)
    assert x1 == pytest.approx(2.438, abs=1e-3)


def test_outward_normal_points_away_from_the_building(p, s):
    """Одна формула n = (-dy, dx)/L даёт наружу на всех трёх участках."""
    f = frame.build(p, s)
    nx, _ = f.outward_normal(f.left_column[0])
    assert nx < -0.99, "левая стойка: нормаль в минус x"
    nx, _ = f.outward_normal(f.right_column[0])
    assert nx > 0.99, "правая стойка: нормаль в плюс x"
    mid = f.arch_elements[len(f.arch_elements) // 2]
    _, ny = f.outward_normal(mid)
    assert ny > 0.99, "конёк: нормаль вверх"
    for e in f.arch_elements:
        assert f.outward_normal(e)[1] > 0, "по всему своду нормаль вверх"


# --------------------------------------------------------------------------
# Грабля q_load
# --------------------------------------------------------------------------


def test_q_load_replaces_instead_of_adding():
    """Закрепление граблей anastruct, из-за которой первый прогон был неверным.

    Тест намеренно фиксирует ОШИБОЧНОЕ поведение библиотеки. Если новая
    версия начнёт складывать нагрузки, он покраснеет — и это надо заметить,
    а не молча получить другой расчёт.
    """
    def v(calls):
        ss = SystemElements(EA=1e6, EI=1e4)
        for i in range(4):
            ss.add_element([[i * 1.0, 0.0], [(i + 1) * 1.0, 0.0]])
        ss.add_support_hinged(1)
        ss.add_support_hinged(5)
        for q, d in calls:
            ss.q_load(q=q, element_id=list(range(1, 5)), direction=d)
        ss.solve()
        return sum(abs(ss.get_node_results_system(node_id=n)["Fy"])
                   for n in (1, 5))

    assert v([(-10, "y")]) == pytest.approx(40.0)
    # второй вызов заменяет первый, а не добавляется к нему
    assert v([(-10, "y"), (-10, "y")]) == pytest.approx(40.0)
    # горизонтальный вызов стирает вертикальную нагрузку целиком
    assert v([(-10, "y"), (3, "x")]) == pytest.approx(0.0)


def test_loads_accumulate_before_commit(p, s):
    """Постоянная и снеговая обязаны сложиться, а не заменить друг друга."""
    d = dead_load(p)
    c1 = snow_cases(p)[0]
    g_only = frame.run_case(p, s, dead=True, name="G")
    s_only = frame.run_case(p, s, snow=c1, name="С1")
    both = frame.run_case(p, s, dead=True, snow=c1, name="G+С1")

    assert g_only.reaction_v == pytest.approx(d.line_design * p.span, rel=0.01)
    assert s_only.reaction_v == pytest.approx(c1.resultant_design, rel=0.01)
    assert both.reaction_v == pytest.approx(
        g_only.reaction_v + s_only.reaction_v, rel=0.005)


# --------------------------------------------------------------------------
# Равновесие
# --------------------------------------------------------------------------


def test_vertical_equilibrium(p, s):
    f = frame.build(p, s)
    frame.add_vertical(f, snow_cases(p)[1].q_at, 1.4)
    fx, fy = _applied(f)
    f.commit()
    f.ss.solve()
    rx, ry = _reactions(f)
    assert abs(fy) == pytest.approx(abs(ry), rel=1e-6)
    assert abs(fx) < 1e-9


def test_wind_equilibrium_by_both_axes(p, s):
    """Ветер даёт и горизонтальную, и вертикальную равнодействующую."""
    w = wind_load(p)
    for variant in (0, 1):
        f = frame.build(p, s)
        frame.add_wind(f, w, ce1_variant=variant)
        fx, fy = _applied(f)
        f.commit()
        f.ss.solve()
        rx, ry = _reactions(f)
        assert abs(fx) == pytest.approx(abs(rx), rel=1e-6)
        assert abs(fy) == pytest.approx(abs(ry), rel=1e-6)
        assert abs(fy) > 1.0, "отсос свода даёт подъёмную силу"


# --------------------------------------------------------------------------
# Сведение к известному решению
# --------------------------------------------------------------------------


def _reference_thrust(p, s, q: float) -> float:
    """Распор двухшарнирной арки той же оси на неподвижных опорах.

    Схема из `test_solver_sanity.py`: вертикальная нагрузка на проекцию,
    поэлементно q*cos(alpha).
    """
    g = p.geometry
    n = 24
    ss = SystemElements(EA=s.arch_EA, EI=s.arch_EI)

    def y(x):
        return math.sqrt(g.radius ** 2 - (x - g.span / 2) ** 2) \
            - (g.radius - g.rise)

    for i in range(n):
        x1, x2 = g.span * i / n, g.span * (i + 1) / n
        ss.add_element([[x1, y(x1)], [x2, y(x2)]])
    ss.add_support_hinged(1)
    ss.add_support_hinged(n + 1)
    for i in range(1, n + 1):
        el = ss.element_map[i]
        cos_a = abs(el.vertex_2.x - el.vertex_1.x) / el.l
        ss.q_load(q=-q * cos_a, element_id=i, direction="y")
    ss.solve()
    return abs(ss.get_node_results_system(node_id=1)["Fx"])


def test_frame_with_rigid_tie_reduces_to_the_two_hinged_arch(p, s):
    """Вторая опора для сборки рамы целиком.

    С очень жёсткой затяжкой и жёсткими стойками пяты арки практически
    неподвижны, значит усилие в затяжке обязано сойтись с распором
    двухшарнирной арки той же оси. Схема-эталон уже сверена на замкнутых
    решениях, поэтому совпадение проверяет именно обвязку: стойки,
    шарниры на оголовках и саму затяжку.
    """
    q = 10.0
    stiff = frame.Sections(chord=s.chord, lattice=s.lattice, column=s.column,
                           truss_h=s.truss_h, n_panel=s.n_panel,
                           tie_diameter=0.5)          # затяжка заведомо жёсткая
    f = frame.build(p, stiff, n_column=4)
    # стойки тоже загрубляем, чтобы пяты не смещались
    for eid in f.left_column + f.right_column:
        f.ss.element_map[eid].EA *= 1e4
        f.ss.element_map[eid].EI *= 1e4
    frame.add_vertical(f, lambda _x: q, 1.0)
    r = frame.solve(f, "эталон")

    assert r.tie_force == pytest.approx(_reference_thrust(p, s, q), rel=0.03)


def test_tie_takes_the_thrust_off_the_columns(p, s):
    """Смысл затяжки: фундаменты не воспринимают распор от вертикальных нагрузок."""
    r = frame.run_case(p, s, dead=True, snow=snow_cases(p)[0], name="РСН-1")
    assert r.tie_force > 50.0
    assert r.thrust < 0.01 * r.tie_force, "распор в базе близок к нулю"


# --------------------------------------------------------------------------
# Работа затяжки
# --------------------------------------------------------------------------


def test_tie_is_in_tension_under_gravity(p, s):
    for case in (None, snow_cases(p)[0], snow_cases(p)[1]):
        r = frame.run_case(p, s, dead=True, snow=case, name="G")
        assert r.tie_force > 0
        assert not r.tie_slack


def test_tie_goes_slack_under_wind_uplift(p, s):
    """Отсос поднимает свод, пролёт укорачивается — пруток сжатие не держит.

    Линейная модель дала бы в затяжке сжатие; движок обязан выключить её и
    отдать распор стойкам, иначе момент в базе занижается.
    """
    w = wind_load(p)
    linear = frame.solve(
        _wind_only_frame(p, s, w), "линейно")
    assert linear.tie_force < 0, "линейная модель действительно сжимает затяжку"

    r = frame.run_case(p, s, dead=True, dead_factor=0.9, wind=w, name="РСН-5")
    assert r.tie_slack
    assert r.tie_force == 0.0
    assert r.thrust > 5.0, "распор ушёл на стойки"
    assert r.column_m_base > linear.column_m_base * 0.5


def _wind_only_frame(p, s, w):
    f = frame.build(p, s)
    frame.add_wind(f, w)
    return f


def test_uplift_nearly_cancels_the_dead_load(p, s):
    """РСН-5 — проверка на отрыв. Остаточная вертикальная реакция мала.

    После обновления веса фермы (0,150 -> 0,037 кПа) постоянная легче,
    и отрыв проявляется сильнее: остаток вырос с ~0,3 до ~0,39 доли
    0,9G. Порог поднят соответственно — смысл проверки (отрыв близок
    к погашению постоянной) сохранён.
    """
    r = frame.run_case(p, s, dead=True, dead_factor=0.9,
                       wind=wind_load(p), name="РСН-5")
    g = frame.run_case(p, s, dead=True, dead_factor=0.9, name="0,9G")
    assert r.reaction_v < 0.45 * g.reaction_v


# --------------------------------------------------------------------------
# Группы предельных состояний
# --------------------------------------------------------------------------


def test_second_limit_state_uses_normative_loads(p, s):
    """Прогибы проверяются на нормативные нагрузки: без gamma_f."""
    c1 = snow_cases(p)[0]
    d = dead_load(p)
    ls1 = frame.run_case(p, s, dead=True, snow=c1, name="I", limit_state=1)
    ls2 = frame.run_case(p, s, dead=True, snow=c1, name="II", limit_state=2)
    assert ls2.reaction_v < ls1.reaction_v
    assert ls2.reaction_v == pytest.approx(
        d.line_norm * p.span + c1.resultant_norm, rel=0.01)
    assert ls2.deflection < ls1.deflection
