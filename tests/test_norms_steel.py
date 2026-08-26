"""Сталь: сопротивления, группа конструкций, холодостойкость.

Опасное место проекта: марка стали не константа, а функция расчётной
температуры и группы конструкций. Тесты фиксируют три вещи, каждая из
которых в расчёте ред. 2 была либо захардкожена, либо отсутствовала:

1. Для гнутосварных профилей действует табл. В.3 (листовой прокат), а не
   В.4/В.5 (фасонный) — по п. 6.2 СП 16. Значения там различаются.
2. Группа конструкций назначается элементу, а не зданию: ферма и колонна
   одного ангара оказываются в разных группах.
3. Ниже минус 45 °С обычная категория качества ГОСТ 30245 не применяется.
"""

import csv

import pytest

from angar.norms import (BASE_GROUPS, DATA, KCV_TABLE, OutOfScope,
                         gost30245_cold_category, kcv_test_required,
                         steel_resistance, structural_group)


def test_every_row_has_a_source():
    with (DATA / "sp16_steel.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows:
        assert r["source"].strip()
        assert "СП 16.13330.2017" in r["source"]
        assert "Изм. 1-6" in r["source"]


def test_design_resistance_never_exceeds_the_characteristic_one():
    """Ry <= Ryn и Ru <= Run — расчётное получено делением на gamma_m >= 1."""
    with (DATA / "sp16_steel.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            assert float(r["Ry"]) <= float(r["Ryn"])
            assert float(r["Ru"]) <= float(r["Run"])


def test_resistance_does_not_grow_with_thickness():
    """Внутри марки толще прокат — сопротивление не выше. Знаковая проверка."""
    rows = {}
    with (DATA / "sp16_steel.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(r["grade"], []).append(
                (float(r["t_lo_mm"]), float(r["Ry"])))
    for grade, seq in rows.items():
        seq.sort()
        ry = [v for _, v in seq]
        assert ry == sorted(ry, reverse=True), grade


def test_c245_matches_the_table():
    s = steel_resistance("С245", 4.0)
    assert (s.Ryn, s.Run, s.Ry, s.Ru) == (245, 370, 240, 360)
    assert "табл. В.3" in s.source


def test_shared_boundary_belongs_to_the_upper_row():
    """При t = 16 мм для С355 действует строка 2,0-16, а не 16-40."""
    assert steel_resistance("С355", 16.0).Ry == 350
    assert steel_resistance("С355", 16.1).Ry == 340


def test_hangar_profile_thickness_is_covered():
    """Стенки ГОСТ 30245 в ходу — 3, 4, 5 мм; С245 их закрывает."""
    for t in (3.0, 4.0, 5.0):
        assert steel_resistance("С245", t).Ry == 240


def test_unknown_grade_and_thickness_are_rejected():
    with pytest.raises(OutOfScope):
        steel_resistance("С390Т", 5.0)
    with pytest.raises(OutOfScope):
        steel_resistance("С245", 25.0)      # у С245 таблица кончается на 20
    with pytest.raises(OutOfScope):
        steel_resistance("С355", 60.0)      # строки свыше 40 мм не загружены


def test_truss_and_column_land_in_different_groups():
    """Ферма растянуто-изгибаемая — база 2; колонна сжатая — база 3."""
    assert BASE_GROUPS["ферма"] == 2
    assert BASE_GROUPS["колонна"] == 3


def test_thin_walled_truss_moves_from_group_2_to_group_3():
    """Примечание 2: при t <= 6 мм номер группы увеличивается на единицу.

    Ферма из профиля со стенкой 4 мм: база 2, поправка даёт 3. Это и есть
    ответ на вопрос AGENTS.md «группа 3 или 4» — 3, и не потому, что склад
    неотапливаемый, а потому, что стенка тонкая.
    """
    g = structural_group("ферма", t_mm=4.0)
    assert g.value == 3
    assert "t <= 6" in g.source


def test_thick_truss_stays_in_group_2():
    """При стенке свыше 6 мм поправка не применяется — остаётся группа 2."""
    assert structural_group("ферма", t_mm=8.0).value == 2


def test_kc3_makes_requirements_stricter():
    """Примечание 1: для КС-3 номер группы уменьшается на единицу."""
    assert structural_group("ферма", t_mm=8.0, kc_class="КС-3").value == 1


def test_no_welds_softens_the_group():
    assert structural_group("ферма", t_mm=8.0, welded=False).value == 3


def test_group_never_leaves_the_range():
    assert structural_group("фахверк", t_mm=3.0, welded=False).value == 4
    assert structural_group("ферма", t_mm=50.0, kc_class="КС-3").value == 1


def test_unknown_element_is_rejected():
    with pytest.raises(OutOfScope):
        structural_group("тент", t_mm=1.0)


def test_cold_category_switches_at_minus_45():
    """ГОСТ 30245, п. 5.2: ниже минус 45 °С — только категория X."""
    assert gost30245_cold_category(-44.0).value == 0
    assert gost30245_cold_category(-45.0).value == 0     # «не ниже» — включая
    assert gost30245_cold_category(-45.1).value == 1
    assert "X" in gost30245_cold_category(-50.0).source


def test_yakutsk_needs_category_x_and_chelny_does_not():
    """Разброс по стране: расчётная температура решает за марку профиля."""
    assert gost30245_cold_category(-52.0).value == 1     # Якутск и севернее
    assert gost30245_cold_category(-30.0).value == 0     # Поволжье


def test_kcv_tests_are_not_required_below_5_mm():
    """Сноска 1 к табл. В.1: при толщине элемента менее 5 мм испытания не нужны."""
    assert not kcv_test_required(3.0)
    assert not kcv_test_required(4.0)
    assert kcv_test_required(5.0)
    assert kcv_test_required(8.0)


def test_kcv_grid_is_honestly_absent():
    """Сетка KCV не занесена — колонки табл. В.1 не разобраны.

    Тест держит признание явным: если кто-то заполнит KCV_TABLE, он обязан
    заодно снять эту проверку и объяснить, как разобрал шапку таблицы.
    """
    assert KCV_TABLE is None
