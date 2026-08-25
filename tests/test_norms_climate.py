"""Климат площадки: приоритет табл. К.1 над картой районов (СП 20, п. 10.2).

Ангары строятся от Краснодара до Камчатки, поэтому регион — вход, а не
константа движка. Тесты фиксируют разброс и правило приоритета.
"""

import csv

import pytest

from angar.norms import (DATA, OutOfScope, UnknownSite, snow_ground,
                         wind_pressure)


def test_every_row_has_a_source():
    """Правило проекта: число без ссылки на пункт в данные не попадает."""
    for name in ("sp20_snow_cities.csv", "sp20_regions.csv"):
        with (DATA / name).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows, f"{name} пуст"
        for r in rows:
            assert r["source"].strip(), f"{name}: пустой source в {r}"
            assert "СП 20.13330.2016" in r["source"]


def test_chelny_city_value_overrides_region_map():
    """Набережные Челны: 2,25 по табл. К.1 против 2,0 по IV району.

    Отчёт ред. 2 взял 2,0 — то есть районную карту там, где норма
    предписывает таблицу городов. Занижение 12,5 %.
    """
    by_city = snow_ground(city="Набережные Челны")
    by_region = snow_ground(region="IV")

    assert by_city.value == pytest.approx(2.25)
    assert by_region.value == pytest.approx(2.0)
    assert by_city.value / by_region.value == pytest.approx(1.125)
    assert "К.1" in by_city.source
    assert "10.1" in by_region.source


def test_geographic_spread_is_tenfold():
    """Разброс по стране — от 0,40 до 4,10 кПа, десятикратный."""
    assert snow_ground(city="Астрахань").value == pytest.approx(0.40)
    assert snow_ground(city="Чита").value == pytest.approx(0.40)
    assert snow_ground(city="Краснодар").value == pytest.approx(1.10)
    assert snow_ground(city="Мурманск").value == pytest.approx(3.20)
    assert snow_ground(city="Южно-Сахалинск").value == pytest.approx(3.85)
    assert snow_ground(city="Петропавловск-Камчатский").value == pytest.approx(4.10)


def test_far_east_is_not_uniform():
    """ДВ неоднороден: Якутск 0,70 против Петропавловска 4,10.

    «Северный объект» сам по себе ничего не задаёт — нужен город.
    """
    yakutsk = snow_ground(city="Якутск").value
    petro = snow_ground(city="Петропавловск-Камчатский").value
    assert yakutsk == pytest.approx(0.70)
    assert petro / yakutsk == pytest.approx(5.857, abs=0.01)


def test_city_value_can_exceed_region_table_maximum():
    """К.1 не сводится к районам: 4,10 больше максимума табл. 10.1 (4,0)."""
    assert snow_ground(city="Петропавловск-Камчатский").value > \
        snow_ground(region="VIII").value


def test_unknown_city_does_not_fall_back_silently():
    """Нет города в К.1 — требуем район явно, а не подставляем наугад."""
    with pytest.raises(UnknownSite):
        snow_ground(city="Урюпинск")
    # с явно заданным районом — считаем
    assert snow_ground(city="Урюпинск", region="III").value == pytest.approx(1.5)


def test_wind_regions():
    assert wind_pressure("II").value == pytest.approx(0.30)
    assert wind_pressure("Ia").value == pytest.approx(0.17)
    assert wind_pressure("VII").value == pytest.approx(0.85)
    # побережье ДВ против средней полосы — почти трёхкратная разница
    assert wind_pressure("VII").value / wind_pressure("II").value == \
        pytest.approx(2.833, abs=0.01)


def test_bad_region_raises():
    with pytest.raises(OutOfScope):
        snow_ground(region="IX")
    with pytest.raises(OutOfScope):
        wind_pressure("VIII")
