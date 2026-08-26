"""Ветровой профиль и коэффициент сноса снега: сверка формул с таблицами.

СП 20 даёт k(ze) и zeta(ze) дважды — таблицами 11.2 и 11.4 и формулами
(11.4) и (11.6), причём п. 11.1.6 говорит «по таблице ... ИЛИ по формуле»,
то есть оба пути равноправны. Это готовая вторая опора: движок считает по
формуле, тест прогоняет её по всем табличным точкам.

Расхождение при этом не нулевое: таблицы округлены до сетки 0,05 (k) и
0,01 (zeta), и округление местами грубее половины шага. Максимум по всем
точкам — 3,0 % у k (тип В, ze = 80 м: формула 1,493 против табличных 1,45)
и 1,0 % у zeta. Знак разный: при ze = 60 м формула, наоборот, ниже
таблицы. То есть выбор ветки не сводится к «в запас», и допуск теста
поэтому двусторонний.

Практически для ангаров это не играет: при высоте до конька 8-10 м
эквивалентная высота ze <= 10 м, и норма прямо предписывает таблицу
(п. 11.1.6, примечание 3) — ветка формулы туда не попадает вовсе.
"""

import csv

import pytest

from angar.norms import (DATA, GAMMA_F_SNOW, GAMMA_F_WIND, MU_PURLIN_LOCAL,
                         NormValue, OutOfScope, _wind_profile,
                         characteristic_size, equivalent_height, snow_ce,
                         snow_ct, snow_kv, wind_k, wind_nu, wind_zeta)

WIND_DATA = ("sp20_wind_k.csv", "sp20_wind_zeta.csv", "sp20_wind_terrain.csv",
             "sp20_wind_nu.csv", "sp20_snow_kv.csv")


def test_every_row_has_a_source():
    """Правило проекта: число без ссылки на пункт в данные не попадает."""
    for name in WIND_DATA:
        with (DATA / name).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows, f"{name} пуст"
        for r in rows:
            assert r["source"].strip(), f"{name}: пустой source в {r}"
            assert "СП 20.13330.2016" in r["source"]


def test_sources_cite_the_edition_we_actually_read():
    """Сверка велась по копии с Изм. 1-6, ссылка обязана называть её."""
    for name in WIND_DATA:
        with (DATA / name).open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                assert "Изм. 1-6" in r["source"], f"{name}: {r['source']}"


@pytest.mark.parametrize("terrain", ["А", "В", "С"])
def test_formula_11_4_matches_table_11_2(terrain):
    """k по формуле (11.4) против табл. 11.2 во всех точках ze >= 10."""
    for ze, tabulated in _wind_profile("sp20_wind_k.csv")[terrain]:
        if ze < 10:
            continue
        assert wind_k(ze, terrain).value == pytest.approx(tabulated, rel=0.03)


@pytest.mark.parametrize("terrain", ["А", "В", "С"])
def test_formula_11_6_matches_table_11_4(terrain):
    """zeta по формуле (11.6) против табл. 11.4 во всех точках ze >= 10."""
    for ze, tabulated in _wind_profile("sp20_wind_zeta.csv")[terrain]:
        if ze < 10:
            continue
        assert wind_zeta(ze, terrain).value == pytest.approx(tabulated,
                                                            rel=0.015)


@pytest.mark.parametrize("terrain", ["А", "В", "С"])
def test_formulas_are_exact_at_ten_metres(terrain):
    """При ze = 10 формулы вырождаются в k10 и zeta10 — тождество."""
    k10 = dict(_wind_profile("sp20_wind_k.csv")[terrain])[10.0]
    z10 = dict(_wind_profile("sp20_wind_zeta.csv")[terrain])[10.0]
    assert wind_k(10.0, terrain).value == pytest.approx(k10, abs=1e-12)
    assert wind_zeta(10.0, terrain).value == pytest.approx(z10, abs=1e-12)


def test_low_heights_come_from_the_table_not_the_formula():
    """До 10 м норма предписывает таблицу (п. 11.1.6, примечание 3).

    Ангарная высота — как раз эта зона: формула (11.4) при ze = 5 дала бы
    для типа В 0,65*0,5^0,4 = 0,4926 против табличных 0,50.
    """
    assert wind_k(5.0, "В").value == pytest.approx(0.50)
    assert "табл. 11.2" in wind_k(5.0, "В").source
    # промежуточное значение — линейная интерполяция между 5 и 10 м
    assert wind_k(7.5, "В").value == pytest.approx(0.575)
    # ниже 5 м таблица не продолжается, действует её первая строка «<= 5»
    assert wind_k(2.0, "В").value == pytest.approx(0.50)


def test_terrain_c_has_a_plateau_in_zeta():
    """У типа С zeta при ze <= 10 м одна и та же — 1,78. Не опечатка."""
    assert wind_zeta(5.0, "С").value == pytest.approx(1.78)
    assert wind_zeta(10.0, "С").value == pytest.approx(1.78)


def test_above_300_metres_is_out_of_scope():
    """П. 11.1.6, примечание 1: выше 300 м — научно-техническое сопровождение."""
    with pytest.raises(OutOfScope):
        wind_k(301.0, "А")
    with pytest.raises(OutOfScope):
        wind_zeta(301.0, "А")


def test_latin_lookalike_terrain_is_rejected():
    """«B» латинская и «В» русская выглядят одинаково — молча не пройдёт."""
    with pytest.raises(OutOfScope):
        wind_k(10.0, "B")


def test_equivalent_height_by_clause_11_1_5():
    """П. 11.1.5, пункт 2 — три случая по соотношению h и d."""
    # а) h <= d — вся высота
    assert equivalent_height(z=3.0, h=8.0, d=20.0) == 8.0
    # б) d < h <= 2d
    assert equivalent_height(z=15.0, h=30.0, d=20.0) == 30.0   # z >= h-d
    assert equivalent_height(z=5.0, h=30.0, d=20.0) == 20.0    # 0 < z < h-d
    # в) h > 2d
    assert equivalent_height(z=50.0, h=60.0, d=20.0) == 60.0   # z >= h-d
    assert equivalent_height(z=30.0, h=60.0, d=20.0) == 30.0   # d < z < h-d
    assert equivalent_height(z=10.0, h=60.0, d=20.0) == 20.0   # z <= d


def test_hangar_equivalent_height_is_the_whole_building():
    """Ангар 12 x 20 м, конёк 8 м: h = 8 <= d = 12, значит ze = h."""
    assert equivalent_height(z=8.0, h=8.0, d=12.0) == 8.0


def test_nu_reproduces_table_11_6_at_nodes():
    """Билинейная интерполяция в узлах обязана давать сами табличные числа."""
    with (DATA / "sp20_wind_nu.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            got = wind_nu(float(r["rho_m"]), float(r["chi_m"])).value
            assert got == pytest.approx(float(r["nu"]), abs=1e-12)


def test_nu_decreases_with_size():
    """Корреляция пульсаций падает с ростом поверхности — знак проверки."""
    assert wind_nu(20.0, 8.0).value > wind_nu(80.0, 8.0).value
    assert wind_nu(20.0, 8.0).value > wind_nu(20.0, 80.0).value


def test_nu_beyond_table_is_rejected():
    with pytest.raises(OutOfScope):
        wind_nu(400.0, 10.0)
    with pytest.raises(OutOfScope):
        wind_nu(10.0, 400.0)


def test_kv_boundaries_of_table_10_2():
    """Границы табл. 10.2: температура lo <= T < hi, скорость v_lo < v <= v_hi."""
    assert snow_kv(-15.0, 4.0, "А").value == pytest.approx(1.4)
    assert snow_kv(-15.0, 6.0, "А").value == pytest.approx(1.3)
    # -15 попадает в строку «-15 <= T < -5», а не в «-25 <= T < -15»:
    # у первой граница включающая, у второй — исключающая
    assert snow_kv(-15.0, 6.1, "А").value == pytest.approx(1.3)
    assert snow_kv(-15.1, 6.1, "А").value == pytest.approx(1.2)
    assert snow_kv(-30.0, 3.5, "В").value == pytest.approx(1.4)


def test_kv_outside_the_table_is_rejected():
    with pytest.raises(OutOfScope):
        snow_kv(-20.0, 2.0, "А")       # v <= 3 м/с таблица не нормирует
    with pytest.raises(OutOfScope):
        snow_kv(-3.0, 5.0, "А")        # T выше минус 5 — п. 10.9а
    with pytest.raises(OutOfScope):
        snow_kv(-20.0, 5.0, "С")       # тип С в табл. 10.2 отсутствует


def test_vaulted_hangar_gets_ce_equal_to_one():
    """Главный практический вывод: для арочного ангара ce = 1,0.

    Ангар 12 x 20 м со стрелой 3 м: f/l = 0,25 при границе п. 10.7 в 0,05,
    уклон в пяте около 45 град при границе 10 град. Снижение по формуле
    (10.2) не применяется — действует п. 10.6. Отчёт ред. 2 держал на этом
    месте метку [Не проверено]; значение определено однозначно.
    """
    ce = snow_ce(slope_deg=45.0, rise_ratio=0.25, lc=20.0, terrain="В",
                 t_jan=-13.0, v_wind=3.6, height=8.0)
    assert ce.value == 1.0
    assert "10.6" in ce.source


def test_flat_roof_gets_the_reduction():
    """Пологое покрытие в том же районе снижение получает — ветка живая."""
    lc = characteristic_size(b=12.0, lmax=20.0)
    ce = snow_ce(slope_deg=5.0, rise_ratio=0.03, lc=lc, terrain="В",
                 t_jan=-13.0, v_wind=3.6, height=8.0)
    # l_c = 2*12 - 12^2/20 = 16,8 м; k(8 м, В) = 0,59 по интерполяции
    # табл. 11.2; ce = (1,4 - 0,4*sqrt(0,59))*(0,8 + 0,002*16,8) = 0,911
    assert ce.value == pytest.approx(0.9109, abs=5e-4)
    assert "10.2" in ce.source


def test_warm_region_blocks_the_reduction():
    """П. 10.9а: при T января выше минус 5 снижение не применяется."""
    ce = snow_ce(slope_deg=5.0, rise_ratio=0.03, lc=50.0, terrain="В",
                 t_jan=-2.0, v_wind=5.0, height=8.0)
    assert ce.value == 1.0
    assert "10.9" in ce.source


def test_ce_is_clamped_to_the_norm_range():
    """Формула (10.2) отсекается снизу 0,5 и сверху 1,0."""
    ce = snow_ce(slope_deg=0.0, rise_ratio=0.0, lc=100.0, terrain="А",
                 t_jan=-30.0, v_wind=10.0, height=100.0)
    assert 0.5 <= ce.value <= 1.0


def test_characteristic_size_is_capped_at_100():
    assert characteristic_size(b=12.0, lmax=20.0) == pytest.approx(16.8)
    assert characteristic_size(b=200.0, lmax=400.0) == 100.0


def test_unheated_tent_roof_has_ct_equal_to_one():
    """Неотапливаемый склад тепловыделений не имеет — ct = 1,0 (п. 10.10)."""
    assert snow_ct().value == 1.0
    assert snow_ct(high_heat_transfer=True, slope_percent=5.0,
                   drainage_ok=True).value == 0.8


def test_load_factors_cite_their_own_clause():
    """Оба gamma_f равны 1,4, но пункты разные — ссылка не общая."""
    assert GAMMA_F_SNOW.value == 1.4
    assert GAMMA_F_WIND.value == 1.4
    assert "10.12" in GAMMA_F_SNOW.source
    assert "11.4" in GAMMA_F_WIND.source


def test_purlin_local_unevenness_coefficient_exists():
    """Примечание 4 к п. 10.4: для прогонов дополнительно mu = 1,1."""
    assert isinstance(MU_PURLIN_LOCAL, NormValue)
    assert MU_PURLIN_LOCAL.value == pytest.approx(1.1)
    assert "10.4" in MU_PURLIN_LOCAL.source
