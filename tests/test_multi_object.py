"""Приёмка конвейера: второй объект без единой правки движка.

Смысл репозитория — не один расчёт, а много объектов на общем движке.
Проверка этого свойства не может быть на словах: тест берёт объект,
противоположный челнинскому по климату и габаритам, собирает нагрузки
тем же кодом и убеждается, что разошлось ровно то, что должно разойтись.

Пара выбрана намеренно:

* Набережные Челны — Sg = 2,25 кПа, расчётная температура −38 °C;
* Петропавловск-Камчатский — Sg = 4,10 кПа (максимум по стране),
  расчётная температура −22 °C.

Морской климат Камчатки ТЕПЛЕЕ Поволжья по расчётной температуре, хотя
снега там почти вдвое больше. Это ровно тот случай, ради которого в
AGENTS.md записано «Дальний Восток неоднороден»: «северный объект» сам по
себе ни снега, ни температуры не задаёт.
"""

import textwrap

import pytest

from angar import norms
from angar.loads import dead_load, read_input, snow_cases, wind_load

CHELNY = "objects/2026-chelny-12x20/входные.yaml"

KAMCHATKA_YAML = textwrap.dedent("""
    объект:
      шифр: demo-kamchatka-18x36
      название: Проверочный объект, Камчатка
      стадия: П
      класс_сооружения: КС-2
    площадка:
      город: Петропавловск-Камчатский
      метеостанция: Петропавловск-Камчатский
      метеостанция_обоснование: Пункт нормируется СП 131 напрямую.
      ветровой_район: VII
      тип_местности: В
    геометрия:
      пролёт: 18.0
      длина: 36.0
      высота_стены: 6.0
      стрела: 4.5
      шаг_рам: 6.0
    покрытие:
      тип: тент ПВХ 900 г/м²
      отапливаемое: false
      защищено_от_ветра: false
      состав:
        - {элемент: Тент ПВХ 900 г/м², q: 0.009, вид: layers_site}
        - {элемент: Прогоны, q: 0.120, вид: metal, оценка: true}
        - {элемент: Ферма арки, приведённо, q: 0.200, вид: metal, оценка: true}
        - {элемент: Связи, распорки, крепёж, q: 0.035, вид: metal, оценка: true}
    сталь:
      марка: С245
""")


@pytest.fixture(scope="module")
def kamchatka(tmp_path_factory):
    path = tmp_path_factory.mktemp("obj") / "входные.yaml"
    path.write_text(KAMCHATKA_YAML, encoding="utf-8")
    return read_input(path)


@pytest.fixture(scope="module")
def chelny():
    return read_input(CHELNY)


def test_engine_needs_no_edit_for_a_new_object(kamchatka):
    """Второй объект читается и считается тем же кодом."""
    assert kamchatka.span == 18.0
    assert dead_load(kamchatka).q_norm_surface == pytest.approx(0.364)
    assert len(snow_cases(kamchatka)) == 2
    assert wind_load(kamchatka).zones


def test_snow_follows_the_city_not_the_engine(chelny, kamchatka):
    """Снег берётся из табл. К.1 по городу: 2,25 против 4,10 кПа."""
    s_ch = snow_cases(chelny)[0].sg.value
    s_kam = snow_cases(kamchatka)[0].sg.value
    assert s_ch == pytest.approx(2.25)
    assert s_kam == pytest.approx(4.10)
    assert s_kam / s_ch == pytest.approx(1.82, abs=0.01)


def test_design_temperature_does_not_follow_latitude(chelny, kamchatka):
    """Камчатка ТЕПЛЕЕ Челнов по расчётной температуре: −22 против −38."""
    t_ch = norms.design_temperature(chelny.station).value
    t_kam = norms.design_temperature(kamchatka.station).value
    assert t_ch == pytest.approx(-38.0)
    assert t_kam == pytest.approx(-22.0)
    assert t_kam > t_ch, "«северный объект» сам по себе температуру не задаёт"
    # обе площадки выше порога категории X ГОСТ 30245
    for t in (t_ch, t_kam):
        assert norms.gost30245_cold_category(t).value == 0


def test_geometry_changes_shift_the_snow_diagram(chelny, kamchatka):
    """Другая стрела — другой уклон, другая эпюра mu, другой пик."""
    assert chelny.f_over_l == pytest.approx(0.25)
    assert kamchatka.f_over_l == pytest.approx(0.25)
    # при равном f/l уклон в пяте совпадает, а абсолютные величины — нет
    assert chelny.geometry.alpha_max == pytest.approx(
        kamchatka.geometry.alpha_max, abs=1e-6)
    q_ch = max(q for _, q in snow_cases(chelny)[1].nodes)
    q_kam = max(q for _, q in snow_cases(kamchatka)[1].nodes)
    # 4,10/2,25 по снегу и 6/5 по шагу рам
    assert q_kam / q_ch == pytest.approx(4.10 / 2.25 * 6.0 / 5.0, rel=1e-6)


def test_wind_region_drives_the_pressure(chelny, kamchatka):
    """w0 = 0,30 кПа во II районе против 0,85 в VII."""
    assert wind_load(chelny).w0.value == pytest.approx(0.30)
    assert wind_load(kamchatka).w0.value == pytest.approx(0.85)


def test_sections_picked_for_one_site_are_not_valid_for_the_other(chelny,
                                                                  kamchatka):
    """Главный довод против переноса сечений между объектами.

    Погонная снеговая нагрузка на раму отличается более чем вдвое —
    сечения, подобранные под Челны, на Камчатке не проходят по определению.
    """
    r_ch = snow_cases(chelny)[0].resultant_design
    r_kam = snow_cases(kamchatka)[0].resultant_design
    assert r_kam / r_ch > 2.0


def test_unknown_station_fails_loudly(tmp_path):
    """Новый регион требует занести станцию, а не подставить соседнюю молча."""
    path = tmp_path / "входные.yaml"
    path.write_text(KAMCHATKA_YAML.replace("метеостанция: Петропавловск-Камчатский",
                                           "метеостанция: Оссора"),
                    encoding="utf-8")
    p = read_input(path)
    with pytest.raises(norms.UnknownSite):
        snow_cases(p)
