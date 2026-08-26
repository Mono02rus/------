"""Сбор нагрузок: разбор входных данных объекта и подстановка в нормы.

Тесты держат три вещи, каждая из которых уже была сделана неправильно в
расчёте ред. 2 и стоила бы занижения нагрузки:

1. **Множителя 0,7 в снеге нет.** Он исчез из формулы (10.1) Изменением
   N 2 от 29.07.2019 вместе с пересмотром Sg. Ред. 2 применила его вместе
   с новыми Sg и вдобавок взяла районное значение вместо городского.
2. **Поверхность и горизонтальная проекция — разные вещи.** Постоянная
   нагрузка собирается на поверхность, снеговая по п. 10.1 — на проекцию.
   Для этой арки коэффициент перехода 1,159.
3. **Расчётная температура — холодные сутки 0,98, а не пятидневка.**
   Ред. 2 взяла −34 °C (пятидневка 0,98); графа 2 табл. 3.1 для Елабуги
   даёт −38 °C.
"""

import math

import pytest

from angar import norms
from angar.loads import (Project, combinations, dead_load, read_input,
                         snow_cases, wind_load)

INPUT = "objects/2026-chelny-12x20/входные.yaml"


@pytest.fixture(scope="module")
def p() -> Project:
    return read_input(INPUT)


def test_input_parses(p):
    assert p.code == "2026-chelny-12x20"
    assert p.city == "Набережные Челны"
    assert p.station == "Елабуга"
    assert p.kc_class == "КС-2"
    assert len(p.roof) == 4


def test_station_substitution_is_written_down(p):
    """Перенос на ближайшую станцию — инженерное решение, не умолчание."""
    assert p.station != p.city
    assert p.station_note, "подстановка станции обязана быть обоснована в yaml"
    assert "Елабуга" in p.station_note


def test_derived_geometry(p):
    """R, дуга и переход к проекции считаются, а не переписываются руками."""
    assert p.geometry.radius == pytest.approx(7.5)
    assert p.geometry.alpha_max == pytest.approx(53.130, abs=1e-3)
    assert p.arc_length == pytest.approx(13.909, abs=1e-3)
    assert p.arc_factor == pytest.approx(1.1591, abs=1e-4)
    assert p.f_over_l == pytest.approx(0.25)
    assert p.h1_over_l == pytest.approx(5.0 / 12.0)


def test_dead_load_uses_its_own_gamma_f_per_row_of_table_7_1(p):
    """Тент — строка «слои на стройплощадке» 1,3, каркас — металл 1,05.

    Вес фермы обновлён по факту подбора (0,150 -> 0,037 кПа, решение
    инженера); сумма изменилась вместе с ним.
    """
    d = dead_load(p)
    by_name = {it.name: g.value for it, g in d.items}
    assert by_name["Тент ПВХ 900 г/м²"] == pytest.approx(1.3)
    assert by_name["Прогоны"] == pytest.approx(1.05)
    assert d.q_norm_surface == pytest.approx(0.176)
    assert d.q_design_surface == pytest.approx(0.009 * 1.3 + 0.167 * 1.05)


def test_dead_load_projection_differs_from_surface(p):
    """Переход на проекцию — умножение на S/l, а не тождество."""
    d = dead_load(p)
    assert d.q_norm_proj == pytest.approx(d.q_norm_surface * p.arc_factor)
    assert d.q_norm_proj > d.q_norm_surface
    assert d.line_design == pytest.approx(d.q_design_proj * p.bay)


def test_dead_load_flags_estimated_rows(p):
    """Приведённый вес каркаса — оценка первой итерации, и это видно."""
    d = dead_load(p)
    assert d.has_estimates
    assert "Ферма арки, приведённо" in d.estimated


def test_snow_has_no_hidden_factor_of_0_7(p):
    """Регрессия на главную ошибку ред. 2.

    В коньке mu_1 = 1, ce = ct = 1, значит S0 обязан равняться Sg.
    Ред. 2 получила там 1,40 кПа: 0,7 * 2,0. Действующая редакция с
    городским Sg = 2,25 даёт 2,25 кПа — в 1,607 раза больше.
    """
    c1 = snow_cases(p)[0]
    s0_ridge = c1.q_at(p.span / 2) / p.bay
    assert s0_ridge == pytest.approx(2.25)
    assert s0_ridge / 1.40 == pytest.approx(1.607, abs=0.01)


def test_snow_ce_and_ct_are_unity_for_this_hangar(p):
    """Свод не пологий -> ce = 1,0 (п. 10.6); склад неотапливаемый -> ct = 1,0."""
    c1 = snow_cases(p)[0]
    assert c1.ce.value == 1.0
    assert c1.ct.value == 1.0
    assert "10.6" in c1.ce.source


def test_variant_1_follows_the_cosine_not_a_constant(p):
    """Вариант 1 — mu_1 = cos(1,5*alpha) в каждой точке, а не mu = 1 везде."""
    c1 = snow_cases(p)[0]
    ridge = c1.q_at(p.span / 2) / p.bay / 2.25
    heel = c1.q_at(0.0) / p.bay / 2.25
    assert ridge == pytest.approx(1.0)
    assert heel == pytest.approx(math.cos(math.radians(1.5 * 53.130)), abs=1e-3)
    assert heel < 0.2, "у пяты mu_1 почти нулевой — эпюра не равномерная"


def test_variant_2_peaks_at_thirty_degrees(p):
    """Пик mu_2 = 2*sin(90°) = 2 стоит в точке alpha = 30 град."""
    c2 = snow_cases(p)[1]
    x_peak, q_peak = max(c2.nodes, key=lambda n: n[1])
    assert q_peak / p.bay / 2.25 == pytest.approx(2.0, abs=1e-6)
    # x = l/2 - R*sin(30°) = 6 - 3,75
    assert x_peak == pytest.approx(2.25, abs=1e-6)


def test_variant_2_kink_survives_the_sampling(p):
    """Излом эпюры обязан попасть в узлы: равномерная сетка его срезает."""
    c2 = snow_cases(p)[1]
    assert any(x == pytest.approx(2.25, abs=1e-9) for x, _ in c2.nodes)


def test_variant_2_halves_the_leeward_side(p):
    """0,5*mu_2 на правой половине — подписано на эпюре рис. Б.2."""
    c2 = snow_cases(p)[1]
    left = c2.q_at(2.25)
    right = c2.q_at(p.span - 2.25)
    assert right == pytest.approx(0.5 * left, rel=1e-6)


def test_variant_2_is_zero_at_the_ridge(p):
    """mu_2 = 2*sin(3*alpha) при alpha = 0 обращается в нуль."""
    c2 = snow_cases(p)[1]
    assert c2.q_at(p.span / 2) == pytest.approx(0.0, abs=1e-9)


def test_snow_resultants_are_positive_and_ordered(p):
    c1, c2 = snow_cases(p)
    assert c1.resultant_norm > 0 and c2.resultant_norm > 0
    assert c1.resultant_design == pytest.approx(c1.resultant_norm * 1.4)


def test_wind_reference_height_is_h1_plus_0_7f(p):
    """П. В.1.3: в ze идёт h = h1 + 0,7f, а не отметка конька 8,0 м."""
    assert p.wind_reference_height == pytest.approx(7.1)
    w = wind_load(p)
    assert w.ze == pytest.approx(7.1)
    assert w.ze != p.wall_h + p.rise


def test_wind_profile_values(p):
    w = wind_load(p)
    assert w.w0.value == pytest.approx(0.30)
    assert w.k.value == pytest.approx(0.563, abs=1e-3)      # табл. 11.2, 7,1 м
    assert w.zeta.value == pytest.approx(1.1528, abs=1e-3)  # табл. 11.4
    assert w.nu.value == pytest.approx(0.7916, abs=1e-3)    # табл. 11.6


def test_wind_zones_cover_walls_and_vault(p):
    names = [z.name for z in wind_load(p).zones]
    assert "стена наветренная" in names
    assert "свод, средняя часть" in names
    assert "свод, подветренная часть" in names


def test_windward_vault_quarter_has_two_variants(p):
    """f/l = 0,25 попадает в зону двух значений ce1 — оба идут в расчёт."""
    zones = [z for z in wind_load(p).zones
             if z.name.startswith("свод, наветренная")]
    assert len(zones) == 2
    assert zones[0].ce.value > 0 > zones[1].ce.value


def test_wind_pulsation_is_added_not_replacing(p):
    """w = wm + wg по формуле (11.5), а не одна из составляющих."""
    z = wind_load(p).zone("свод, средняя часть")
    assert z.w_norm == pytest.approx(z.wm + z.wg)
    assert z.w_design == pytest.approx(z.w_norm * 1.4)
    assert z.w_design < 0, "средняя часть свода работает на отсос"


def test_combinations_use_psi_from_the_norm():
    """psi_t1 = 1,0, psi_t2 = 0,9 (п. 6.4); разгружающая постоянная 0,9 (п. 7.3)."""
    by_name = {c.name: c for c in combinations()}
    assert dict(by_name["РСН-3"].terms)["W"] == pytest.approx(0.9)
    assert dict(by_name["РСН-4"].terms)["W"] == pytest.approx(1.0)
    assert dict(by_name["РСН-4"].terms)["С1"] == pytest.approx(0.9)
    assert dict(by_name["РСН-5"].terms)["G"] == pytest.approx(0.9)


def test_both_orders_of_snow_and_wind_are_considered():
    """Какая из двух кратковременных основная — заранее неизвестно."""
    combos = {c.name: dict(c.terms) for c in combinations()}
    assert combos["РСН-3"]["С1"] > combos["РСН-3"]["W"]
    assert combos["РСН-4"]["W"] > combos["РСН-4"]["С1"]


def test_design_temperature_is_the_coldest_day_not_the_five_day(p):
    """Ред. 2 взяла −34 °C — это пятидневка 0,98. Нужны сутки 0,98: −38 °C."""
    t = norms.design_temperature(p.station)
    assert t.value == pytest.approx(-38.0)
    assert t.value != -34.0
    assert "сутки" in t.source


def test_steel_grade_passes_the_cold_check(p):
    """При −38 °C обычная категория ГОСТ 30245 ещё применима."""
    t = norms.design_temperature(p.station).value
    assert norms.gost30245_cold_category(t).value == 0
    assert norms.steel_resistance(p.steel_grade, 4.0).Ry == 240
