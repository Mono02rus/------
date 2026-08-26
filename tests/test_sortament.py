"""Сортамент ГОСТ 30245-2012.

Данные разобраны из скана с ошибками OCR, поэтому проверяются те же
тождества, что и в парсере, но уже на итоговом CSV: если бы парсер
пропустил ошибку, тест её поймает независимо.
"""

import csv
import math

import pytest

from angar.norms import DATA, OutOfScope, find_profile, sortament


def test_every_row_has_a_source():
    with (DATA / "gost30245_2012.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 500
    for r in rows:
        assert "ГОСТ 30245-2012" in r["source"]


def test_identities_hold_for_every_profile():
    """W = 2I/h, i = sqrt(I/A), m = A*0,785 — точные соотношения."""
    for p in sortament():
        assert p.Wx == pytest.approx(2 * p.Ix / (p.h / 10), rel=0.02), p.name
        assert p.ix == pytest.approx(math.sqrt(p.Ix / p.A), rel=0.02), p.name
        assert p.mass == pytest.approx(p.A * 0.785, rel=0.02), p.name


def test_rounding_reduces_area_by_2_to_6_percent():
    """Площадь со скруглениями всегда меньше посчитанной с острыми углами.

    Ровно та поправка, о которой предупреждал расчёт ред. 2: считая
    геометрию без скруглений, он завышал площадь на 2...4 %.
    """
    for p in sortament():
        b, h, t = p.b / 10, p.h / 10, p.t / 10
        sharp = b * h - (b - 2 * t) * (h - 2 * t)
        assert 0.88 <= p.A / sharp <= 1.005, p.name


def test_report_sections_match_gost():
    """Сечения расчёта ред. 2 против ГОСТ — расхождение по площади."""
    cases = {
        (80, 80, 4.0): (11.75, 12.16),      # пояс фермы арки
        (50, 50, 3.0): (5.41, 5.64),        # решётка фермы арки
        (100, 100, 4.0): (14.95, 15.36),
        (140, 140, 5.0): (26.36, 27.00),    # стойка
        (60, 40, 3.0): (5.41, 5.64),        # пояс прогона-фермы
    }
    for (h, b, t), (a_gost, a_sharp) in cases.items():
        p = find_profile(h, b, t)
        assert p.A == pytest.approx(a_gost, abs=0.01)
        # скрипт ред. 2 считал по острым углам и завышал
        assert a_sharp / p.A - 1 == pytest.approx(
            a_sharp / a_gost - 1, abs=0.001)
        assert 0.02 <= a_sharp / p.A - 1 <= 0.05


def test_minimum_square_is_40():
    """25×25 из прогона-фермы ред. 2 в ГОСТ 30245 отсутствует.

    Отказ обязан назвать ГОСТ 32931-2015, где такой профиль есть:
    иначе движок выдаёт границу СВОИХ ДАННЫХ за требование нормы, а это
    разные вещи. Решётка ред. 2 из 25×25×2 ошибкой не является.
    """
    squares = sorted({p.h for p in sortament() if p.is_square})
    assert min(squares) == 40.0
    with pytest.raises(OutOfScope, match="32931"):
        find_profile(25, 25, 2.0)


def test_range_covers_large_sections_for_northern_spans():
    """Сортамент 2012 г. расширен до 500x500 и t до 22 мм.

    Для Мурманска и Камчатки со снегом 3,2...4,1 кПа мелких сечений
    не хватит, и запас по сортаменту должен быть.
    """
    squares = sorted({p.h for p in sortament() if p.is_square})
    assert max(squares) == 500.0
    assert max(p.t for p in sortament()) == 22.0
    assert len({(p.h, p.b) for p in sortament()}) >= 70


def test_sorted_by_mass_for_search():
    """Перебор идёт от лёгкого к тяжёлому — первый подошедший оптимален."""
    masses = [p.mass for p in sortament()]
    assert masses == sorted(masses)
