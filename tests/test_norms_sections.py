"""Нормы, на которых стоит подбор сечений: гибкости, phi_e, стенка, gamma_n.

Здесь закрываются числа, которые до сих пор жили без единой проверки:
таблица Д.3 (367 значений, занесённых руками), формула eta из табл. Д.2,
таблица 9, предельные гибкости и коэффициент надёжности по
ответственности.

ВТОРАЯ ОПОРА ДЛЯ ТАБЛ. Д.3. Формулы у phi_e нет — норма даёт только
сетку, — поэтому сверять её с независимым вычислением не с чем. Опоры
здесь три, и все три независимы от чьей-либо памяти:

* блок 8 x 9 значений, снятый с рендера страницы 241 издания, лежит в
  тесте эталоном и сверяется с CSV построчно;
* вся таблица обязана монотонно убывать по обеим осям — транскрипционная
  опечатка в одной цифре почти наверняка ломает монотонность;
* интерполятор в узлах обязан возвращать ровно узловое значение.
"""

import pytest

from angar import norms
from angar.norms import OutOfScope

# Блок табл. Д.3, снятый с рендера с. 241 (в издании значения х1000).
# Строки — условная гибкость, столбцы — приведённый эксцентриситет mef.
PHI_E_MEF = (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
PHI_E_PAGE = {
    0.5: (967, 922, 850, 782, 722, 669, 620, 577, 538),
    1.0: (925, 854, 778, 711, 653, 600, 563, 520, 484),
    1.5: (875, 804, 716, 647, 593, 548, 507, 470, 439),
    2.0: (813, 742, 653, 587, 536, 496, 457, 425, 397),
    2.5: (742, 672, 587, 526, 480, 442, 410, 383, 357),
    3.0: (667, 597, 520, 465, 425, 395, 365, 342, 320),
    3.5: (587, 522, 455, 408, 375, 350, 325, 303, 287),
    4.0: (505, 447, 394, 356, 330, 309, 289, 270, 256),
}


# --------------------------------------------------------------------------
# Табл. Д.3 — коэффициент устойчивости при сжатии с изгибом
# --------------------------------------------------------------------------


@pytest.mark.parametrize("lb", sorted(PHI_E_PAGE))
def test_phi_e_matches_the_printed_page(lb):
    """Занесённые значения совпадают со снятыми со страницы издания."""
    for mef, printed in zip(PHI_E_MEF, PHI_E_PAGE[lb]):
        assert norms.phi_e(lb, mef).value == pytest.approx(printed / 1000)


def test_phi_e_decreases_along_both_axes():
    """Монотонность по lambda_bar и по mef — сито для опечаток.

    Физика однозначна: и рост гибкости, и рост эксцентриситета только
    снижают коэффициент устойчивости. Одна переставленная цифра в
    367 значениях почти наверняка нарушит порядок.
    """
    table = {(l, m): v for l, m, v in norms._phi_e_table()}
    lams = sorted({l for l, _ in table})
    mefs = sorted({m for _, m in table})

    for lb in lams:
        row = [table[(lb, m)] for m in mefs if (lb, m) in table]
        assert all(b < a for a, b in zip(row, row[1:])), f"строка {lb}"
    for mef in mefs:
        col = [table[(l, mef)] for l in lams if (l, mef) in table]
        assert all(b < a for a, b in zip(col, col[1:])), f"столбец {mef}"


def test_phi_e_interpolation_returns_nodes_exactly():
    """В узлах сетки интерполяция обязана вернуть само узловое значение."""
    for lb, mef, val in norms._phi_e_table():
        assert norms.phi_e(lb, mef).value == pytest.approx(val)


def test_phi_e_interpolates_between_nodes():
    """Между узлами — билинейно: середина клетки равна среднему четырёх."""
    corners = [norms.phi_e(lb, mef).value
               for lb in (1.0, 1.5) for mef in (0.5, 0.75)]
    assert norms.phi_e(1.25, 0.625).value == pytest.approx(
        sum(corners) / 4, rel=1e-9)


def test_phi_e_refuses_the_ragged_edge():
    """У обрыва таблицы интерполяции нет — там OutOfScope, а не догадка.

    Сетка обрывается блоками: при mef 2,5...6,5 строки идут до
    lambda_bar 8,0, при mef 7...20 — до 5,5. Точка за обрывом четырьмя
    узлами не окружена.
    """
    with pytest.raises(OutOfScope):
        norms.phi_e(9.0, 3.0)          # строка 9,0 есть только до mef 2,0
    with pytest.raises(OutOfScope):
        norms.phi_e(7.0, 10.0)         # столбец 10 кончается на 5,5
    with pytest.raises(OutOfScope):
        norms.phi_e(0.3, 1.0)          # ниже начала сетки


# --------------------------------------------------------------------------
# Табл. Д.2, тип 4 — коэффициент влияния формы сечения
# --------------------------------------------------------------------------


def test_eta_box_formula_of_type_4():
    """(1,35-0,05m) - 0,01(5-m)*lambda_bar при 0,1 <= m <= 5 и lb <= 5."""
    assert norms.eta_box(1.0, 2.0).value == pytest.approx(
        (1.35 - 0.05 * 1.0) - 0.01 * (5 - 1.0) * 2.0)
    # при m = 5 второе слагаемое обнуляется и eta не зависит от гибкости
    assert norms.eta_box(5.0, 0.0).value == pytest.approx(1.1)
    assert norms.eta_box(5.0, 5.0).value == pytest.approx(1.1)


def test_eta_box_is_1_1_outside_the_first_cell():
    """При m > 5 или lambda_bar > 5 табл. Д.2 даёт ровно 1,1."""
    assert norms.eta_box(6.0, 2.0).value == 1.1
    assert norms.eta_box(1.0, 6.0).value == 1.1
    assert norms.eta_box(20.0, 9.0).value == 1.1


def test_eta_box_refuses_outside_the_table():
    with pytest.raises(OutOfScope):
        norms.eta_box(0.05, 2.0)       # ниже 0,1
    with pytest.raises(OutOfScope):
        norms.eta_box(25.0, 2.0)       # выше 20


# --------------------------------------------------------------------------
# Табл. 9 — местная устойчивость стенки коробчатого сечения
# --------------------------------------------------------------------------


def test_wall_slenderness_of_box_section():
    """Формулы (25) и (26): 1,2 при lb <= 1, дальше 1,0+0,2lb и потолок 1,6."""
    assert norms.wall_slenderness_box(0.5).value == 1.2
    assert norms.wall_slenderness_box(1.0).value == 1.2
    assert norms.wall_slenderness_box(2.0).value == pytest.approx(1.4)
    assert norms.wall_slenderness_box(3.0).value == pytest.approx(1.6)
    assert norms.wall_slenderness_box(9.0).value == 1.6


def test_wall_limit_in_plain_ratio_of_hef_to_t():
    """Потолок 1,6 в привычных единицах: hef/t <= 46,9 для С245.

    Число зафиксировано, чтобы предел табл. 9 можно было сверить глазами
    с любым справочником, не пересчитывая условную гибкость. Заодно оно
    показывает, что профили ГОСТ 30245 в местную устойчивость упираются
    не скоро: у □300x300x6 отношение hef/t = 46, у более толстых меньше.
    """
    limit = 1.6 / norms.slenderness_bar(1.0, 240.0)
    assert limit == pytest.approx(46.9, abs=0.1)


def test_corner_radius_of_bent_profile():
    """ГОСТ 30245, прим. 2: R = 2,0t / 2,5t / 3,0t по толщине."""
    assert norms.corner_radius(4.0).value == pytest.approx(8.0)
    assert norms.corner_radius(6.0).value == pytest.approx(12.0)   # граница
    assert norms.corner_radius(8.0).value == pytest.approx(20.0)
    assert norms.corner_radius(10.0).value == pytest.approx(25.0)  # граница
    assert norms.corner_radius(12.0).value == pytest.approx(36.0)


# --------------------------------------------------------------------------
# Табл. 32 и 33 — предельные гибкости
# --------------------------------------------------------------------------


def test_compressed_limits_of_tables_32():
    """Поз. 1а и 4: 180-60alpha; поз. 2а: 210-60alpha."""
    assert norms.slenderness_limit("пояс", alpha=1.0).value == 120.0
    assert norms.slenderness_limit("колонна", alpha=1.0).value == 120.0
    assert norms.slenderness_limit("решётка", alpha=1.0).value == 150.0


def test_alpha_is_floored_at_half():
    """Примечание к табл. 32: alpha принимается не менее 0,5."""
    assert norms.slenderness_limit("пояс", alpha=0.1).value == 150.0
    assert norms.slenderness_limit("пояс", alpha=0.5).value == 150.0


def test_group_4_raises_the_limit_by_10_percent():
    """П. 10.4.2 — и только для группы 4."""
    base = norms.slenderness_limit("пояс", alpha=1.0).value
    assert norms.slenderness_limit("пояс", alpha=1.0, group=4).value == \
        pytest.approx(base * 1.1)
    assert norms.slenderness_limit("пояс", alpha=1.0, group=3).value == base


def test_tension_limit_is_the_static_column():
    """Табл. 33: при статических нагрузках поз. 1 и 2 дают 400, не 250/350.

    250 и 350 стоят в колонке «динамических, приложенных непосредственно
    к конструкции»; примечание 6 относит туда нагрузки для расчёта на
    усталость и с коэффициентами динамичности, а снег и ветер ангара к
    ним не относятся.
    """
    assert norms.slenderness_limit("пояс", tension=True).value == 400.0
    assert norms.slenderness_limit("решётка", tension=True).value == 400.0
    assert "статических" in norms.slenderness_limit("пояс", tension=True).source


def test_compressed_element_needs_alpha():
    with pytest.raises(ValueError):
        norms.slenderness_limit("пояс")


def test_unknown_element_raises():
    with pytest.raises(OutOfScope):
        norms.slenderness_limit("фахверк", alpha=1.0)
    with pytest.raises(OutOfScope):
        norms.slenderness_limit("колонна", tension=True)


# --------------------------------------------------------------------------
# ГОСТ 27751 — коэффициент надёжности по ответственности
# --------------------------------------------------------------------------


def test_gamma_n_values_of_table_2():
    assert norms.gamma_n("КС-1").value == 0.8
    assert norms.gamma_n("КС-2").value == 1.0
    assert norms.gamma_n("КС-3").value == 1.1


def test_unknown_class_raises():
    with pytest.raises(OutOfScope):
        norms.gamma_n("КС-4")


# --------------------------------------------------------------------------
# Табл. Д.1 СП 20 — предельные прогибы
# --------------------------------------------------------------------------


def test_deflection_nodes_of_the_main_column():
    """Высота свыше 6 м: узлы 1/3/6/24/36 -> 120/150/200/250/300."""
    for span, n in ((1.0, 120), (3.0, 150), (6.0, 200),
                    (24.0, 250), (36.0, 300)):
        assert norms.deflection_limit(span, room_height_m=8.0).value == \
            pytest.approx(n)


def test_deflection_nodes_of_the_bracketed_column():
    """Высота до 6 м: скобки сдвигают узлы влево — 12 -> 250, 24 -> 300."""
    assert norms.deflection_limit(12.0, room_height_m=5.0).value == \
        pytest.approx(250)
    assert norms.deflection_limit(24.0, room_height_m=5.0).value == \
        pytest.approx(300)
    assert norms.deflection_limit(6.0, room_height_m=6.0).value == \
        pytest.approx(200)


def test_the_two_columns_differ_where_it_matters():
    """На 18 м прочтения расходятся: 275 против 233 — это не округление."""
    low = norms.deflection_limit(18.0, room_height_m=5.0).value
    tall = norms.deflection_limit(18.0, room_height_m=8.0).value
    assert low == pytest.approx(250 + 50 * (18 - 12) / (24 - 12))
    assert tall == pytest.approx(200 + 50 * (18 - 6) / (24 - 6))
    assert low > tall


def test_deflection_holds_beyond_the_last_node():
    """Строки записаны как «l <= 1» и «l >= 36 (24)» — за сеткой держится."""
    assert norms.deflection_limit(0.5, room_height_m=8.0).value == 120
    assert norms.deflection_limit(50.0, room_height_m=8.0).value == 300
    assert norms.deflection_limit(50.0, room_height_m=5.0).value == 300


def test_deflection_source_names_the_column():
    """Какое прочтение примечания 3 применено — видно в источнике."""
    assert "скобочная" in norms.deflection_limit(
        12.0, room_height_m=5.0).source
    assert "основная" in norms.deflection_limit(
        12.0, room_height_m=8.0).source
