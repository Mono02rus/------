"""Сейсмика: движок отвечает «требуется/не требуется», но не считает.

Тест здесь защищает не арифметику, а честность: при сейсмичности 7+
результат обязан быть громким отказом с объяснением, а не молчаливым
пропуском. Молчаливый пропуск и есть худший исход — записка выглядит
полной, хотя проверки не было.
"""

import pytest

from angar import loads, seismic

INPUT = "objects/2026-chelny-12x20/входные.yaml"


def test_chelny_is_outside_the_seismic_region():
    """Челны — 5 баллов, расчёт не требуется по п. 3.11 СП 14."""
    p = loads.read_input(INPUT)
    assert p.seismic_intensity == 5
    v = seismic.verdict(p.seismic_intensity)
    assert not v.required
    assert "не требуется" in v.message


@pytest.mark.parametrize("balls", [6, 7, 8, 9])
def test_seismic_regions_demand_a_calculation_the_engine_refuses(balls):
    """От 6 баллов расчёт требуется, и движок прямо говорит, что не умеет."""
    v = seismic.verdict(balls)
    assert v.required
    assert not v.engine_can_do_it
    assert "НЕ" in v.message and "динамической модели" in v.message
    assert any("сейсмическую проверку не проходили" in n for n in v.notes)


def test_eight_balls_bans_one_sided_fillet_welds():
    """П. 14.1 СП 16 действует независимо от расчёта."""
    assert any("односторонние угловые швы" in n
               for n in seismic.verdict(8).notes)
    assert not any("односторонние угловые швы" in n
                   for n in seismic.verdict(7).notes)


def test_kamchatka_style_object_gets_the_warning(tmp_path):
    """Объект в сейсмическом районе обязан получить отказ, а не тишину."""
    text = open(INPUT, encoding="utf-8").read().replace(
        "сейсмичность: 5", "сейсмичность: 9")
    path = tmp_path / "входные.yaml"
    path.write_text(text, encoding="utf-8")
    p = loads.read_input(path)
    assert seismic.verdict(p.seismic_intensity).required
